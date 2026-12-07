# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One worker of a co-resident MPS server; see examples/inference/run_mps_server.sh.

torchrun starts two workers per GPU. The first half of a node's workers are the
server's engine ranks; the second half run the prompt prefills of the engine rank on
their GPU. Takes the server's command line plus the MPS options below.
"""

import argparse
import os
import sys


def sm_percent(value):
    percent = int(value)
    if not 1 <= percent <= 100:
        raise argparse.ArgumentTypeError("expected an integer from 1 to 100")
    return percent


def client_priority(value):
    priorities = {"normal": 0, "below-normal": 1, "0": 0, "1": 1}
    if value not in priorities:
        raise argparse.ArgumentTypeError("expected normal (0) or below-normal (1)")
    return priorities[value]


def policy_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    preferred = os.environ.get("PREFERRED_ROLE", "equal")
    if preferred not in ("equal", "prefill", "decode"):
        parser.error("PREFERRED_ROLE must be equal, prefill or decode")
    for role in ("prefill", "decode"):
        parser.add_argument(
            f"--{role}-sm-percent",
            type=sm_percent,
            default=os.environ.get(f"{role.upper()}_SM_PERCENT", "100"),
            metavar="1..100",
            help=f"MPS active-thread percentage for {role} (default 100)",
        )
        priority = (
            os.environ.get("CUDA_MPS_CLIENT_PRIORITY", "0")
            if preferred == "equal"
            else str(int(role != preferred))
        )
        parser.add_argument(
            f"--{role}-priority",
            type=client_priority,
            default=priority,
            metavar="{normal,below-normal}",
            help=f"MPS client priority for {role} (default normal, also accepts 0 or 1)",
        )
    parser.add_argument(
        "--prefill-expert-model-parallel-size",
        type=int,
        default=None,
        metavar="N",
        help="Expert-parallel size of each prefill replica (default: the engine's). "
        "Must divide the engine's expert-parallel size.",
    )
    return parser


def main():
    parser = policy_parser()
    if sys.argv[1:] in (["--help"], ["-h"]):
        parser.print_help()
        return
    policy, server_argv = parser.parse_known_args()
    # Before CUDA initializes: the MPS client settings of this worker's role.
    local_rank, local_world = int(os.environ["LOCAL_RANK"]), int(os.environ["LOCAL_WORLD_SIZE"])
    role = ("decode", "prefill")[2 * local_rank // local_world]
    percent = getattr(policy, f"{role}_sm_percent")
    priority = getattr(policy, f"{role}_priority")
    os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percent)
    os.environ["CUDA_MPS_CLIENT_PRIORITY"] = str(priority)
    print(f"MPS {role} requested {percent}% active threads, client priority {priority}", flush=True)

    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
    )
    import torch

    from examples.inference.launch_inference_server import initialize, serve
    from megatron.inference.mps import (
        assign_coresident_rank,
        build_coresident_groups,
        build_engine,
        run_prefill_worker,
    )

    sizes = argparse.ArgumentParser(add_help=False)
    sizes.add_argument("--expert-model-parallel-size", type=int, default=1)
    sizes.add_argument("--tensor-model-parallel-size", type=int, default=1)
    # The last occurrence wins, matching the full argument parser.
    known = sizes.parse_known_args(server_argv)[0]
    layout = assign_coresident_rank(
        role,
        decode_ep=known.expert_model_parallel_size,
        prefill_ep=policy.prefill_expert_model_parallel_size or known.expert_model_parallel_size,
        tp=known.tensor_model_parallel_size,
    )
    sys.argv = [sys.argv[0], *server_argv]
    args = initialize()
    groups = build_coresident_groups(layout)
    if role == "decode":
        serve(args, *build_engine(args, layout, groups))
    else:
        with torch.no_grad():
            run_prefill_worker(args, layout, groups)


if __name__ == "__main__":
    main()
