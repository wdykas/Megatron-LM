# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One worker of a co-resident green-context server; see examples/inference/run_green_server.sh.

torchrun starts one worker per GPU. Each worker loads the checkpoint as its prefill model,
binds a decode engine to the same weights and serves: the engine runs on the main thread,
the prompt prefills on a worker thread, each in a CUDA green context over its own SMs.
Takes the server's command line plus the options below.
"""

import argparse
import os
import sys


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def sm_counts(value):
    if value == "auto":
        return value
    counts = [positive_int(count) for count in value.split(",") if count]
    if not counts:
        raise argparse.ArgumentTypeError("expected one or more SM counts")
    return counts


def sm_scheduler(name, drain_ms):
    """The factory of the named SM scheduler, or None for the default."""
    if name is None:
        return None
    from megatron.core.inference.coresident import sm_scheduler as schedulers

    drain_time = drain_ms * 1e-3
    if name == "demand":
        return lambda total, decode, prefill, wave: schedulers.DemandSmScheduler(
            total, decode, prefill, drain_time=drain_time
        )
    if name == "drain":
        return lambda total, decode, prefill, wave: schedulers.DrainSmScheduler(
            total, decode, prefill, drain_time=drain_time, min_tokens=wave // 2
        )
    if name == "rate":
        return lambda total, decode, prefill, wave: schedulers.RateSmScheduler(
            total, decode, prefill
        )
    if name == "latency":
        return lambda total, decode, prefill, wave: schedulers.LatencySmScheduler(
            total, decode, prefill
        )
    if name.startswith("fixed:"):
        sms = int(name.split(":", 1)[1])
        return lambda total, decode, prefill, wave: schedulers.FixedSplitScheduler(
            total, decode, prefill, prefill_sms=sms
        )
    raise ValueError(f"Unknown SM scheduler {name!r}")


def policy_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    confine = parser.add_mutually_exclusive_group()
    confine.add_argument(
        "--coresident-decode-sms",
        type=sm_counts,
        metavar="N[,N...]",
        help="Disjoint SM splits: beside a prefill round, decode steps use one of these SM "
        "counts and the round the remaining SMs (rounded to the GPU's SM-group size); "
        "otherwise each may use every SM. The SM scheduler picks the split per round.",
    )
    confine.add_argument(
        "--coresident-prefill-sms",
        type=sm_counts,
        metavar="auto|N[,N...]",
        help="Run the decode engine on every SM and confine prefill rounds while decode "
        "requests run: to N SMs, or with several counts, to one of them picked per round "
        "by the SM scheduler. auto (the default) derives the counts from the GPU: the "
        "largest partition that leaves decode one SM group and its halvings, plus the "
        "whole GPU while no decode request runs, as many as fit in memory.",
    )
    parser.add_argument(
        "--coresident-prefill-whole-gpu",
        action="store_true",
        help="Run prefill rounds on the whole GPU while no decode request runs (one more "
        "set of prefill CUDA graphs).",
    )
    parser.add_argument(
        "--coresident-sm-policy",
        default=None,
        metavar="{latency,rate,demand,drain,fixed:N}",
        help="SM scheduler: rate (default with decode over every SM) compares the prefill "
        "shares by the steady-state rate at which each costs request latency, measuring each "
        "in turn; latency gives each round the share that adds the least request latency for "
        "that round; demand "
        "(default with --coresident-decode-sms) sizes prefill to keep the prompt queue "
        "stable (at least about half the GPU) and decode to its measured needs; drain gives "
        "prefill the smallest share that drains the queued prompt tokens in time; fixed:N "
        "gives prefill N SMs while decodes run.",
    )
    parser.add_argument(
        "--coresident-prefill-drain-ms",
        type=float,
        default=200.0,
        metavar="MS",
        help="Milliseconds within which the demand and drain policies aim to compute the "
        "queued prompt tokens (default 200).",
    )
    parser.add_argument(
        "--coresident-prefill-cuda-graphs",
        type=positive_int,
        default=16,
        metavar="N",
        help="Evenly spaced CUDA graph sizes prefill captures up to "
        "--inference-cuda-graph-max-tokens (default 16); waves replay the smallest that "
        "holds them.",
    )
    parser.add_argument(
        "--coresident-decode-collective-tolerance-us",
        type=float,
        default=2.0,
        metavar="US",
        help="Decode's spinning collectives keep the fewest blocks (leaving the rest to "
        "prefill's) whose all-gather + reduce-scatter at decode's largest step is at most US "
        "microseconds slower than with the most blocks decode may have, as measured at "
        "startup (default 2).",
    )
    parser.add_argument(
        "--coresident-switch-interval-us",
        type=float,
        default=200.0,
        metavar="US",
        help="Python thread switch interval in microseconds (default 200): how long one "
        "thread's Python can hold the interpreter while the other waits for it.",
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
    # Load every kernel up front. A kernel loaded lazily at its first launch may need the
    # whole context to synchronize, and that waits for the other role's kernels, which
    # can be waiting for peer GPUs whose matching work this launch holds back: a deadlock.
    os.environ["CUDA_MODULE_LOADING"] = "EAGER"
    # Give the process's streams separate hardware queues. With few connections (1 is a
    # common setting for Megatron's tensor-parallel scripts) work on one role's streams,
    # including the blocking copies of each step's bookkeeping, queues behind the other
    # role's kernels, which can be collectives spinning until peer GPUs whose matching
    # work waits the same way: a deadlock across ranks.
    if int(os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "8")) < 32:
        print("green server: setting CUDA_DEVICE_MAX_CONNECTIONS=32", flush=True)
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "32"
    parser = policy_parser()
    if sys.argv[1:] in (["--help"], ["-h"]):
        parser.print_help()
        return
    policy, server_argv = parser.parse_known_args()
    sys.path.append(
        os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
    )
    from examples.inference.launch_inference_server import initialize, serve
    from megatron.inference.coresident import assign_green_rank, build_green_groups, serve_green

    sizes = argparse.ArgumentParser(add_help=False)
    sizes.add_argument("--expert-model-parallel-size", type=int, default=1)
    sizes.add_argument("--tensor-model-parallel-size", type=int, default=1)
    # The last occurrence wins, matching the full argument parser.
    known = sizes.parse_known_args(server_argv)[0]
    layout = assign_green_rank(
        decode_ep=known.expert_model_parallel_size,
        prefill_ep=policy.prefill_expert_model_parallel_size or known.expert_model_parallel_size,
        tp=known.tensor_model_parallel_size,
    )
    sys.argv = [sys.argv[0], *server_argv]
    args = initialize()
    groups = build_green_groups(layout)
    serve_green(
        args,
        layout,
        groups,
        serve,
        decode_sms=policy.coresident_decode_sms or (),
        prefill_sms=policy.coresident_prefill_sms
        or ("auto" if not policy.coresident_decode_sms else ()),
        sm_scheduler=sm_scheduler(
            policy.coresident_sm_policy, policy.coresident_prefill_drain_ms
        ),
        switch_interval=policy.coresident_switch_interval_us * 1e-6,
        drain_time=policy.coresident_prefill_drain_ms * 1e-3,
        prefill_graphs=policy.coresident_prefill_cuda_graphs,
        prefill_whole_gpu=policy.coresident_prefill_whole_gpu,
        decode_collective_tolerance_us=policy.coresident_decode_collective_tolerance_us,
    )


if __name__ == "__main__":
    main()
