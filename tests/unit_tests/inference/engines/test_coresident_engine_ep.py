# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for co-resident engines in an expert-parallel group, served by the coordinator.

The test serves requests, pauses, suspends, resumes and stops.

Run with torchrun on 2 or more GPUs. The tests skip unless CUDA_MODULE_LOADING=EAGER is set
(see `check_cuda_env`).
"""

import asyncio
import sys

import pytest
import torch
import zmq

from megatron.core.activations import squared_relu
from megatron.core.inference.config import CoresidentConfig, InferenceConfig
from megatron.core.inference.coresident.engine import (
    CoresidentDynamicInferenceEngine,
    serving_engine,
)
from megatron.core.inference.coresident.green_context import green_contexts_supported
from megatron.core.inference.coresident.prefill_worker import check_cuda_env
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator
from megatron.core.inference.engines.dynamic.loop import EngineState
from megatron.core.inference.inference_client import InferenceClient
from megatron.core.inference.inference_request import Status
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_inference_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.test_data_parallel_inference_coordinator import DummyTokenizer
from tests.unit_tests.test_utilities import Utils

VOCAB = 128
MAX_SEQ_LEN = 2048


def _model():
    model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_ffn_hidden_size=128,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        expert_model_parallel_size=Utils.world_size,
        transformer_impl="inference_optimized",
        inference_moe_token_dispatcher_type="nvls",
        inference_grouped_gemm_backend="torch",
        activation_func=squared_relu,
        normalization="RMSNorm",
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        use_cpu_initialization=True,
        cuda_graph_impl="local",
        inference_rng_tracker=True,
    )
    model = GPTModel(
        config=config,
        transformer_layer_spec=get_gpt_layer_with_inference_spec(num_experts=4),
        vocab_size=VOCAB,
        max_sequence_length=MAX_SEQ_LEN,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda().eval()


def _engine(model):
    config = InferenceConfig(
        max_requests=8,
        max_tokens=512,
        buffer_size_gb=0.2,
        block_size_tokens=256,
        max_sequence_length=MAX_SEQ_LEN,
        num_cuda_graphs=4,
        use_cuda_graphs_for_non_decode_steps=True,
        enable_prefix_caching=True,
        coresident=CoresidentConfig(),
        # Tests run without binding ranks to GPU-local CPUs.
        require_gpu_local_cpu_affinity=False,
    )
    # The coordinator process gets a copy of the tokenizer.
    tokenizer = DummyTokenizer(vocab_size=VOCAB)
    return build_dynamic_inference_engine(model=model, tokenizer=tokenizer, inference_config=config)


async def _serve(client, prompts):
    params = SamplingParams(num_tokens_to_generate=8, termination_id=-1, top_k=1)
    futures = [client.add_request(prompt=prompt, sampling_params=params) for prompt in prompts]
    results = await asyncio.wait_for(asyncio.gather(*futures), timeout=120)
    assert all(result["status"] == Status.COMPLETED.name for result in results)


@pytest.fixture
def expert_parallel_env():
    if Utils.world_size < 2:
        pytest.skip("requires 2 or more GPUs (torchrun)")
    if not green_contexts_supported() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires green contexts")
    try:
        check_cuda_env()
    except RuntimeError as error:
        pytest.skip(str(error))
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)
    yield
    delete_cuda_graphs()
    NVLSAllGatherVDispatcher._delete_buffers()
    SymmetricMemoryManager.destroy()
    Utils.destroy_model_parallel()


@pytest.mark.internal
def test_coresident_expert_parallel_serving(expert_parallel_env):
    asyncio.run(_serve_expert_parallel())


async def _serve_expert_parallel():
    model = _model()
    engine = _engine(model)
    assert isinstance(engine, CoresidentDynamicInferenceEngine)
    # Both roles' collectives run in symmetric memory with one-block barriers.
    assert SymmetricMemoryManager.decoupled_barriers()
    rank = torch.distributed.get_rank()
    context = zmq.Context()
    communicator = AsyncZMQCommunicator(context, process_group=None)
    client = None
    try:
        address = await engine.start_listening_to_data_parallel_coordinator()
        await asyncio.wait_for(communicator.all_reduce_max(1), timeout=60)
        if rank == 0:
            client = InferenceClient(address)
            client.start()
            # Prompts of different lengths, some longer than a prefill wave, so the ranks'
            # waves differ and idle ranks join their peers' rounds with dummy forwards.
            lengths = (5, 700, 40, 300, 9, 1200, 64, 280)
            prompts = [torch.randint(1, VOCAB, (n,)).tolist() for n in lengths]
            await _serve(client, prompts)

            client.pause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
            client.suspend_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.SUSPENDED), timeout=60)
            # While suspended, the engine loop keeps scheduling, but the thread stays free:
            # default stream, normal barriers, no engine holding the thread state.
            await asyncio.sleep(0.05)
            assert serving_engine() is None
            assert not SymmetricMemoryManager.decoupled_barriers()
            assert torch.cuda.current_stream() == torch.cuda.default_stream()
            client.resume_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RESUMED), timeout=120)
            client.unpause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=60)

            # The same prompts again, now hitting the prefix cache.
            await _serve(client, prompts)
            client.pause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
            client.stop_engines()
        await asyncio.wait_for(engine.engine_loop_task, timeout=120)
        assert engine.state == EngineState.STOPPED
    finally:
        if client is not None:
            client.stop()
        communicator.close()
        context.term()


def _serve_while_rank_1_fails(failure):
    """Serve under the coordinator (EP2) while rank 1 fails in its prefill thread or its
    engine's step. Run as a script with torchrun by
    test_coresident_engine.py::test_a_failing_rank_fails_the_server."""
    Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=2)
    engine = _engine(_model())

    def fail(*args):
        raise RuntimeError(f"injected {failure} failure")

    if torch.distributed.get_rank() == 1:
        if failure == "prefill":
            engine._worker.executor._prefill = fail
        else:
            engine._collect = fail

    async def serve():
        communicator = AsyncZMQCommunicator(zmq.Context(), process_group=None)
        address = await engine.start_listening_to_data_parallel_coordinator()
        await asyncio.wait_for(communicator.all_reduce_max(1), timeout=60)
        if torch.distributed.get_rank() == 0:
            client = InferenceClient(address)
            client.start()
            await _serve(client, [torch.randint(1, VOCAB, (n,)).tolist() for n in (5, 700, 40)])
        await engine.engine_loop_task

    asyncio.run(serve())


if __name__ == "__main__":
    _serve_while_rank_1_fails(sys.argv[1])
