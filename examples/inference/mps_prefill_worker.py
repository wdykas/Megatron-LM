# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill process paired with a `launch_inference_server.py --mps-prefill-store` rank.

Takes the server's command line. `--expert-model-parallel-size` may be smaller than
the server's; see examples/inference/run_mps_server.sh.
"""

import argparse
import os
import sys

import torch

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
)

from examples.inference.launch_inference_server import add_serve_args
from megatron.inference.mps import assign_prefill_rank, run_prefill_worker
from megatron.inference.utils import inference_config_from_args
from megatron.training import get_args, initialize_megatron
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import set_run_config


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expert-model-parallel-size", type=int, default=1)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=1)
    # The last occurrence wins, matching the full argument parser.
    known = parser.parse_known_args()[0]
    prefill_ep = known.expert_model_parallel_size
    decode_ep = int(os.environ.get("MPS_DECODE_EP", prefill_ep))
    assign_prefill_rank(prefill_ep, decode_ep, known.tensor_model_parallel_size)
    args = parse_and_validate_args(
        extra_args_provider=add_serve_args,
        args_defaults={"no_load_rng": True, "no_load_optim": True},
    )
    if args.mps_prefill_store is None:
        raise ValueError("--mps-prefill-store is required")
    set_run_config(inference_config_from_args(args))
    initialize_megatron()
    with torch.no_grad():
        run_prefill_worker(get_args(), args.mps_prefill_store)


if __name__ == "__main__":
    main()
