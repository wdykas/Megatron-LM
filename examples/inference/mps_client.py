# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply per-role MPS settings and expert parallelism, then start the role's workers."""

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


def main(argv):
    parser = policy_parser()
    if argv in (["--help"], ["-h"]):
        parser.print_help()
        return
    if not argv or argv[0] not in ("native", "prefill", "decode") or "--exec" not in argv:
        parser.error("expected ROLE [policy and model arguments] --exec COMMAND ...")
    role = argv[0]
    boundary = argv.index("--exec")
    settings, forwarded = parser.parse_known_args(argv[1:boundary])
    command = argv[boundary + 1 :]
    if not command:
        parser.error("missing worker command")
    if role == "native":
        for key in (
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
            "CUDA_MPS_CLIENT_PRIORITY",
            "CUDA_MPS_PIPE_DIRECTORY",
            "CUDA_MPS_LOG_DIRECTORY",
        ):
            os.environ.pop(key, None)
    else:
        if role == "prefill" and settings.prefill_expert_model_parallel_size:
            # The engine's size stays in the model arguments; the prefill job overrides it.
            engine = argparse.ArgumentParser(add_help=False)
            engine.add_argument("--expert-model-parallel-size", type=int, default=1)
            decode_ep = engine.parse_known_args(forwarded)[0].expert_model_parallel_size
            os.environ["MPS_DECODE_EP"] = str(decode_ep)
            forwarded += [
                "--expert-model-parallel-size",
                str(settings.prefill_expert_model_parallel_size),
            ]
        percent = getattr(settings, f"{role}_sm_percent")
        priority = getattr(settings, f"{role}_priority")
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(percent)
        os.environ["CUDA_MPS_CLIENT_PRIORITY"] = str(priority)
        print(
            f"MPS {role} requested {percent}% active threads and client priority {priority}",
            flush=True,
        )
    os.execvp(command[0], [*command, *forwarded])


if __name__ == "__main__":
    main(sys.argv[1:])
