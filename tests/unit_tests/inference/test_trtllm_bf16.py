# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the TRT-LLM routed MoE path (BF16 and MXFP8 experts) and the EP token-sum
consensus."""

import pytest
import torch

from megatron.core.inference.batch_dimensions_utils import InferenceBatchDimensions
from megatron.core.inference.moe import trtllm_bf16


def _reference(hidden, routing, probs, fc1, fc2, local_offset):
    """fp32 squared-ReLU MoE over the local experts; non-local / -1 ids contribute nothing."""
    out = torch.zeros(hidden.shape[0], fc2.shape[1], device=hidden.device)
    for e in range(fc1.shape[0]):
        tok, slot = (routing == e + local_offset).nonzero(as_tuple=True)
        if tok.numel():
            h = torch.relu(hidden[tok].float() @ fc1[e].float().t()) ** 2
            y = h.bfloat16().float() @ fc2[e].float().t()
            out.index_add_(0, tok, y * probs[tok, slot][:, None])
    return out


@pytest.mark.internal
@pytest.mark.skipif(
    not trtllm_bf16.HAVE_FLASHINFER_TRTLLM_BF16, reason="needs FlashInfer trtllm_bf16_routed_moe"
)
class TestTrtllmBf16RoutedMoe:

    # Ultra-like expert shape (scaled down) and a non-128 intermediate to exercise padding.
    @pytest.mark.parametrize("hidden,inter", [(1024, 1280), (512, 320)])
    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("valid,rows", [(1, 8), (37, 64), (64, 64)])
    def test_bounded_rows_match_reference(self, hidden, inter, out_dtype, valid, rows):
        from flashinfer.fused_moe.core import ActivationType

        torch.manual_seed(valid)
        num_experts, local, offset, topk, buffer_rows = 64, 8, 16, 6, 256
        fc1 = (torch.randn(local, inter, hidden, device="cuda") * hidden**-0.5).bfloat16()
        fc2 = (torch.randn(local, hidden, inter, device="cuda") * inter**-0.5).bfloat16()
        w1, w2, padded = trtllm_bf16.build_trtllm_weights(fc1, fc2, gated=False)

        # Worst-case buffers holding stale garbage, as after an earlier larger step.
        h = (torch.randn(buffer_rows, hidden, device="cuda") * 0.5).bfloat16()
        r = torch.randint(0, num_experts, (buffer_rows, topk), device="cuda")
        p = torch.rand(buffer_rows, topk, device="cuda")
        r[:valid] = torch.rand(valid, num_experts, device="cuda").topk(topk, dim=1).indices
        p[:valid] = p[:valid] / p[:valid].sum(1, keepdim=True)
        # Rows in [valid, rows) keep stale expert ids; pack_routing's real-token-count mask
        # routes them to -1 (on the server this happens per rank, before the dispatch).
        out = torch.full((buffer_rows, hidden), 7.0, device="cuda", dtype=out_dtype)
        valid_t = torch.tensor([valid], dtype=torch.int32, device="cuda")

        with torch.inference_mode():
            packed = trtllm_bf16.pack_routing(r, p, valid_t)
            trtllm_bf16.trtllm_routed_moe_forward(
                h,
                packed,
                w1,
                w2,
                num_experts=num_experts,
                local_expert_offset=offset,
                intermediate_size=padded,
                activation_type=ActivationType.Relu2.value,
                rows=rows,
                out=out,
                valid_tokens=valid_t,
            )
            finalized = trtllm_bf16.trtllm_routed_moe_forward(
                h,
                packed,
                w1,
                w2,
                num_experts=num_experts,
                local_expert_offset=offset,
                intermediate_size=padded,
                activation_type=ActivationType.Relu2.value,
                rows=rows,
            )
        torch.cuda.synchronize()
        ref = _reference(h[:valid], r[:valid], p[:valid], fc1, fc2, offset)
        scale = ref.norm().clamp_min(1e-6)
        assert (out[:valid].float() - ref).norm() / scale < 2e-2
        assert (finalized[:valid].float() - ref).norm() / scale < 2e-2
        # Rows past the valid prefix are never written.
        assert torch.all(out[valid:] == 7.0)

    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("valid,rows", [(1, 8), (37, 64), (64, 64)])
    def test_mxfp8_matches_routed_mxfp8_and_reference(self, out_dtype, valid, rows):
        """MXFP8 experts through the shared path (pack_routing, trtllm_finalize into `out`) match
        the FlashInfer routed MXFP8 path on the same weights, and an fp32 reference loosely."""
        from flashinfer.fused_moe.core import ActivationType

        from megatron.core.inference.moe.flashinfer_mxfp8 import (
            HAVE_FLASHINFER_ROUTED_MXFP8,
            flashinfer_routed_mxfp8_moe,
        )
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        if not HAVE_FLASHINFER_ROUTED_MXFP8 or torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("routed MXFP8 needs Blackwell and FlashInfer >= 0.6.4")

        def stacked(weight):
            q = [MXFP8Tensor.from_bf16(e, backend="triton") for e in weight]
            return MXFP8Tensor(
                data=torch.stack([e.data for e in q]).contiguous(),
                scale=torch.stack([e.scale for e in q]).contiguous(),
                backend="triton",
                dtype=torch.bfloat16,
            )

        torch.manual_seed(valid)
        num_experts, local, offset, topk, hidden, inter, buffer_rows = 64, 8, 16, 6, 1024, 1280, 256
        fc1 = (torch.randn(local, inter, hidden, device="cuda") * hidden**-0.5).bfloat16()
        fc2 = (torch.randn(local, hidden, inter, device="cuda") * inter**-0.5).bfloat16()
        w1, w2, padded = trtllm_bf16.build_trtllm_weights(stacked(fc1), stacked(fc2), gated=False)

        h = (torch.randn(buffer_rows, hidden, device="cuda") * 0.5).bfloat16()
        r = torch.randint(0, num_experts, (buffer_rows, topk), device="cuda")
        p = torch.rand(buffer_rows, topk, device="cuda")
        r[:valid] = torch.rand(valid, num_experts, device="cuda").topk(topk, dim=1).indices
        p[:valid] = p[:valid] / p[:valid].sum(1, keepdim=True)
        out = torch.full((buffer_rows, hidden), 7.0, device="cuda", dtype=out_dtype)
        valid_t = torch.tensor([valid], dtype=torch.int32, device="cuda")
        relu2 = ActivationType.Relu2.value

        with torch.inference_mode():
            packed = trtllm_bf16.pack_routing(r, p, valid_t)
            trtllm_bf16.trtllm_routed_moe_forward(
                h,
                packed,
                w1,
                w2,
                num_experts=num_experts,
                local_expert_offset=offset,
                intermediate_size=padded,
                activation_type=relu2,
                rows=rows,
                out=out,
                valid_tokens=valid_t,
            )
            routed = flashinfer_routed_mxfp8_moe(
                h[:valid],
                r[:valid],
                p[:valid],
                w1,
                w2,
                num_experts=num_experts,
                local_expert_offset=offset,
                activation_type=relu2,
            )
        torch.cuda.synchronize()
        got = out[:valid].float()
        ref = _reference(h[:valid], r[:valid], p[:valid], fc1, fc2, offset)
        scale = ref.norm().clamp_min(1e-6)
        # Same kernel and quantization; only the finalize differs (fp32 vs the kernel's bf16 sum).
        assert (got - routed.float()).norm() / scale < 2e-2
        # MXFP8 weights and activations against the BF16-weight fp32 reference.
        assert (got - ref).norm() / scale < 1e-1
        assert torch.all(out[valid:] == 7.0)


@pytest.mark.internal
class TestPackRouting:

    # (rows, topk, real token count, SP row offset): real count is in the global pre-SP frame.
    @pytest.mark.parametrize(
        "rows,topk,real,offset",
        [(1, 22, 1, 0), (64, 22, 37, 0), (300, 6, 300, 0), (5, 8, None, 0), (16, 22, 40, 32)],
    )
    def test_matches_torch(self, rows, topk, real, offset):
        torch.manual_seed(rows)
        ids = torch.randint(-1, 512, (rows, topk), device="cuda")
        probs = torch.rand(rows, topk, device="cuda")
        real_t = None if real is None else torch.tensor([real], dtype=torch.int32, device="cuda")
        ref = (ids.to(torch.int32) << 16) | (
            probs.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        )
        if real is not None:
            ref[max(0, real - offset) :] = -1 << 16
        got = trtllm_bf16.pack_routing(ids, probs, real_t, row_offset=offset)
        assert torch.equal(got, ref)


class _FakeGroup:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


class _FakeZmq:
    """Reduces the local values with fixed peer values, like the EP leader would."""

    def __init__(self, peers):
        self.peers = peers  # list of (token_count, is_non_decode, no_graph, eager_tokens)

    def sync_all_reduce_max_and_sum(self, max_vals, sum_vals):
        rows = [(*max_vals, *sum_vals)] + self.peers
        return tuple(max(r[i] for r in rows) for i in range(3)), (sum(r[3] for r in rows),)


class TestEpMoeRowBoundConsensus:

    @pytest.fixture(autouse=True)
    def _group_size(self, monkeypatch):
        # get_pg_size returns 1 without an initialized process group.
        from megatron.core.inference import batch_dimensions_utils

        monkeypatch.setattr(batch_dimensions_utils, "get_pg_size", lambda g: g.size())

    def test_all_decode_reduces_max_and_sum(self):
        local = InferenceBatchDimensions(token_count=5, prefill_req_count=0, decode_req_count=5)
        zmq = _FakeZmq([(9, 0, 0, 64), (3, 0, 0, 64), (1, 0, 0, 64)])
        state = InferenceBatchDimensions.sync_ep_moe_row_bound_state(
            local, True, 64, ep_group=_FakeGroup(4), ep_zmq_communicator=zmq
        )
        assert state == (9, False, False, 256)

    def test_prefill_with_graphs_everywhere(self):
        local = InferenceBatchDimensions(token_count=5, prefill_req_count=0, decode_req_count=5)
        zmq = _FakeZmq([(256, 1, 0, 256), (3, 0, 0, 64)])
        state = InferenceBatchDimensions.sync_ep_moe_row_bound_state(
            local, True, 64, ep_group=_FakeGroup(3), ep_zmq_communicator=zmq
        )
        assert state == (256, True, False, 256 + 128)

    def test_any_rank_without_graph(self):
        local = InferenceBatchDimensions(token_count=5, prefill_req_count=0, decode_req_count=5)
        zmq = _FakeZmq([(4096, 1, 1, 4096), (3, 0, 0, 64)])
        state = InferenceBatchDimensions.sync_ep_moe_row_bound_state(
            local, True, 64, ep_group=_FakeGroup(3), ep_zmq_communicator=zmq
        )
        assert state == (4096, True, True, 4096 + 128)

    def test_ep1_is_local(self):
        local = InferenceBatchDimensions(token_count=5, prefill_req_count=1, decode_req_count=4)
        state = InferenceBatchDimensions.sync_ep_moe_row_bound_state(
            local, False, 64, ep_group=_FakeGroup(1)
        )
        assert state == (5, True, True, 64)


@pytest.mark.internal
@pytest.mark.skipif(
    not trtllm_bf16.HAVE_FLASHINFER_TRTLLM_BF16, reason="needs FlashInfer trtllm_bf16_routed_moe"
)
class TestNarrowedTrtllmStacks:

    def test_expert_rows_of_converted_stacks(self):
        """A co-resident decoder whose EP is a multiple of the exporter's maps a contiguous
        slice of the converted stacks: BlockMajorK keeps one leading row per expert, so the
        slice equals the conversion of the slice and runs as that rank's local experts."""
        from flashinfer.fused_moe.core import ActivationType

        torch.manual_seed(0)
        num_experts, topk, hidden, inter, tokens = 64, 6, 512, 320, 48
        owner_local, owner_offset, start, count = 8, 16, 4, 4
        fc1 = (torch.randn(owner_local, inter, hidden, device="cuda") * hidden**-0.5).bfloat16()
        fc2 = (torch.randn(owner_local, hidden, inter, device="cuda") * inter**-0.5).bfloat16()
        w1, w2, padded = trtllm_bf16.build_trtllm_weights(fc1, fc2, gated=False)
        n1, n2 = w1.narrow(0, start, count), w2.narrow(0, start, count)
        assert n1.is_contiguous() and n2.is_contiguous()
        r1, r2, r_padded = trtllm_bf16.build_trtllm_weights(
            fc1[start : start + count], fc2[start : start + count], gated=False
        )
        assert r_padded == padded
        assert torch.equal(n1.view(torch.uint8), r1.view(torch.uint8))
        assert torch.equal(n2.view(torch.uint8), r2.view(torch.uint8))

        h = (torch.randn(tokens, hidden, device="cuda") * 0.5).bfloat16()
        decode_offset = owner_offset + start
        # Every token routes to one expert of the decoder's slice and topk - 1 others outside it.
        scores = torch.rand(tokens, num_experts, device="cuda")
        scores[:, decode_offset : decode_offset + count] = -1
        inside = decode_offset + torch.arange(tokens, device="cuda")[:, None] % count
        r = torch.cat([inside, scores.topk(topk - 1, dim=1).indices], dim=1)
        p = torch.rand(tokens, topk, device="cuda")
        p = p / p.sum(1, keepdim=True)
        with torch.inference_mode():
            out = trtllm_bf16.trtllm_routed_moe_forward(
                h,
                trtllm_bf16.pack_routing(r, p),
                n1,
                n2,
                num_experts=num_experts,
                local_expert_offset=decode_offset,
                intermediate_size=padded,
                activation_type=ActivationType.Relu2.value,
                rows=tokens,
            )
        torch.cuda.synchronize()
        ref = _reference(
            h, r, p, fc1[start : start + count], fc2[start : start + count], decode_offset
        )
        assert (out.float() - ref).norm() / ref.norm().clamp_min(1e-6) < 2e-2


# MoE layer level: InferenceGroupedMLP + inference dispatchers + co-resident weight sharing
# ──────────────────────────────────────────────────────────────────────────────────

_NVLS_MAX_TOKENS = 512


def _make_layer_config(**overrides):
    from megatron.core.activations import squared_relu
    from megatron.core.transformer.transformer_config import TransformerConfig
    from tests.unit_tests.test_utilities import Utils

    kwargs = dict(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=4,
        num_moe_experts=8,
        # Not a multiple of 128, so the intermediate dimension is padded.
        moe_ffn_hidden_size=320,
        moe_router_topk=4,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        activation_func=squared_relu,
        normalization="RMSNorm",
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        transformer_impl="inference_optimized",
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=Utils.world_size,
        use_cpu_initialization=True,
        inference_grouped_gemm_backend="trtllm_bf16_routed",
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def test_config_rejects_tanh_clamp():
    with pytest.raises(ValueError, match="activation_func_tanh_clamp_scale"):
        _make_layer_config(expert_model_parallel_size=1, activation_func_tanh_clamp_scale=16.0)


@pytest.mark.internal
@pytest.mark.skipif(
    not trtllm_bf16.HAVE_FLASHINFER_TRTLLM_BF16, reason="needs FlashInfer trtllm_bf16_routed_moe"
)
class TestTrtllmMoELayer:

    @classmethod
    def setup_class(cls):
        from megatron.training.initialize import _set_random_seed
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)
        _set_random_seed(seed_=123, data_parallel_random_init=False)

    @classmethod
    def teardown_class(cls):
        from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )
        from tests.unit_tests.test_utilities import Utils

        NVLSAllGatherVDispatcher._delete_buffers()
        SymmetricMemoryManager.destroy()
        Utils.destroy_model_parallel()

    @staticmethod
    def _make_layer(dispatcher, **overrides):
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.parallel_state import get_expert_model_parallel_group
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NCCLAllGatherDispatcher,
            NVLSAllGatherVDispatcher,
        )
        from tests.unit_tests.test_utilities import Utils

        if dispatcher == "nvls":
            if Utils.world_size < 2 or Utils.world_size & (Utils.world_size - 1):
                pytest.skip("NVLS dispatcher requires a power-of-two EP size > 1.")
        config = _make_layer_config(inference_moe_token_dispatcher_type=dispatcher, **overrides)
        if dispatcher == "nvls":
            if NVLSAllGatherVDispatcher._symm_agv_packed is None:
                NVLSAllGatherVDispatcher.allocate_buffers(
                    per_rank_worst_case_token_count=_NVLS_MAX_TOKENS,
                    topk=config.moe_router_topk,
                    hidden_size=config.hidden_size,
                    tp_ep_group=get_expert_model_parallel_group(),
                    packed_routing=True,
                )
        else:
            NCCLAllGatherDispatcher.allocate_buffers()
        return get_inference_optimized_moe_spec()(config=config), config

    @staticmethod
    def _hidden_states(local_tokens, hidden_size, seed=0):
        generator = torch.Generator(device="cuda").manual_seed(
            seed + 1000 * torch.distributed.get_rank()
        )
        hidden = torch.randn(local_tokens, 1, hidden_size, device="cuda", generator=generator)
        return hidden.to(torch.bfloat16)

    @pytest.mark.parametrize(
        "dispatcher,uneven", [("nccl", False), ("nvls", False), ("nvls", True)]
    )
    def test_matches_training_path_and_frees_canonical_weights(self, dispatcher, uneven):
        from megatron.core.inference.utils import InferenceMode
        from megatron.core.transformer.moe.token_dispatcher_inference import (
            NVLSAllGatherVDispatcher,
        )

        layer, config = self._make_layer(dispatcher)
        layer = layer.cuda().eval()
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        # NCCL AllGather (non-v) needs equal token counts on every rank.
        local_tokens = 17 + rank if uneven else 32
        hidden_states = self._hidden_states(local_tokens, config.hidden_size)
        # Without a context, stand in for its EP consensus: with uneven ranks local rows x EP
        # does not bound the gathered rows, the EP-wide token sum does.
        NVLSAllGatherVDispatcher.set_host_rows_bound(
            sum(17 + r for r in range(world)) if uneven else None
        )
        try:
            with torch.no_grad():
                training_output, _ = layer(hidden_states.clone())
                with InferenceMode.active():
                    inference_output, _ = layer(hidden_states.clone())
        finally:
            NVLSAllGatherVDispatcher.set_host_rows_bound(None)

        experts = layer.experts
        assert experts._canonical_expert_weights_consumed
        assert experts._trtllm_intermediate_size == 384
        assert experts._trtllm_fc1_weight.shape[0] == experts.num_local_experts
        assert all(
            getattr(linear, f"weight{i}").numel() == 0
            for linear in (experts.linear_fc1, experts.linear_fc2)
            for i in range(experts.num_local_experts)
        )
        assert inference_output.shape == training_output.shape
        assert inference_output.dtype == torch.bfloat16
        cosine = torch.nn.functional.cosine_similarity(
            inference_output.float().flatten(0, 1), training_output.float().flatten(0, 1), dim=-1
        )
        assert cosine.min().item() > 0.99, cosine.min().item()
        with torch.no_grad(), pytest.raises(AssertionError, match="trtllm_bf16_routed"):
            layer(hidden_states.clone())

    def test_coresident_decoder_binds_converted_weights(self):
        """The prefill model's converted stacks bind to a meta-built decoder in the converted
        state, which reproduces the owner's output without reconverting."""
        from megatron.core.inference.coresident import ipc
        from megatron.core.inference.utils import InferenceMode
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.inference.coresident import _MetaFactories

        prefill, config = self._make_layer("nccl")
        prefill = prefill.cuda().eval()
        ep = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        try:
            full_tensors, expert_bytes = ipc.local_decode_weights(prefill, rank, ep)
            trtllm_state = ipc.trtllm_expert_state(prefill)
            # Decode EP twice the exporter's: each decoder maps half of its local experts.
            tensors, half_bytes = ipc.local_decode_weights(prefill, 2 * rank + 1, 2 * ep)
        finally:
            InferenceMode.unset_active()
        experts = prefill.experts
        assert trtllm_state == {"experts": experts._trtllm_intermediate_size}
        stack_bytes = sum(
            w.numel() * w.element_size()
            for w in (experts._trtllm_fc1_weight, experts._trtllm_fc2_weight)
        )
        assert expert_bytes == stack_bytes and 2 * half_bytes == stack_bytes
        half = experts.num_local_experts // 2
        fc1_view = tensors["experts._trtllm_fc1_weight"]
        assert fc1_view.shape[0] == half
        assert fc1_view.data_ptr() == experts._trtllm_fc1_weight[half].data_ptr()
        assert not any(".weight" in name and "linear_fc" in name for name in tensors)

        meta_config = _make_layer_config(
            inference_moe_token_dispatcher_type="nccl",
            use_cpu_initialization=False,
            perform_initialization=False,
            init_model_with_meta_device=True,
        )
        with _MetaFactories(), torch.device("meta"):
            decoder = get_inference_optimized_moe_spec()(config=meta_config)
        ipc.bind_decode_tensors(decoder, full_tensors, trtllm_state)

        bound = decoder.experts
        assert bound._concatenated_weights_built and bound._canonical_expert_weights_consumed
        assert bound._trtllm_intermediate_size == experts._trtllm_intermediate_size
        assert bound._trtllm_fc1_weight.data_ptr() == experts._trtllm_fc1_weight.data_ptr()
        assert bound._trtllm_fc2_weight.data_ptr() == experts._trtllm_fc2_weight.data_ptr()
        assert all(
            not getattr(linear, f"weight{i}").is_meta and getattr(linear, f"weight{i}").numel() == 0
            for linear in (bound.linear_fc1, bound.linear_fc2)
            for i in range(bound.num_local_experts)
        )

        hidden_states = self._hidden_states(32, config.hidden_size, seed=7)
        with torch.no_grad(), InferenceMode.active():
            expected, _ = prefill(hidden_states.clone())
            actual, _ = decoder(hidden_states.clone())
        assert bound._trtllm_fc1_weight.data_ptr() == experts._trtllm_fc1_weight.data_ptr()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
