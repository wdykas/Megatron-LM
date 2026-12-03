#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Start a single-node pair of Megatron inference workers on CUDA MPS.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help ]]; then
    echo "Start the shared HTTP server: $0 MODEL_ARGS... [--host HOST] [--port PORT]"
    echo "Supply --prompts for the offline tensor-parallel GPT example."
    exec "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" --help
fi
entry=examples.inference.mps_http_server
args=()
for arg in "$@"; do
    [[ $arg != --serve ]] || continue
    if [[ $arg == --prompts ]]; then entry=examples.inference.shared_prefill_decode; fi
    args+=("$arg")
done
if (( $# == 0 )); then
    echo "Usage: bash $0 MODEL_ARGS... [--host HOST] [--port PORT]" >&2
    exit 2
fi
# Resolve ordinals using CUDA's actual visibility (including the allocation mask).
# Physical UUIDs remain unambiguous when the MPS daemon remaps devices.
if [[ ! ${CUDA_VISIBLE_DEVICES:-} =~ ^GPU-[[:xdigit:]-]+(,GPU-[[:xdigit:]-]+)*$ ]]; then
    CUDA_VISIBLE_DEVICES=$("${PYTHON_EXECUTABLE:-python}" -c '
import torch
print(",".join("GPU-" + str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
               for i in range(torch.cuda.device_count())))')
    export CUDA_VISIBLE_DEVICES
fi
if [[ -z $CUDA_VISIBLE_DEVICES ]]; then echo "No visible CUDA device" >&2; exit 2; fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ $entry == examples.inference.mps_http_server && ${#devices[@]} != 1 ]]; then
    echo "Select one GPU UUID per shared HTTP replica." >&2
    exit 2
fi
workers=()
started_mps=0
rendezvous_dir=$(mktemp -d)
stop_workers() {
    if (( ${#workers[@]} )); then
        kill -TERM "${workers[@]}" 2>/dev/null || true
        wait "${workers[@]}" 2>/dev/null || true
    fi
    if (( started_mps )); then nvidia-cuda-mps-control <<< quit || true; fi
    rm -rf -- "$rendezvous_dir"
}
trap stop_workers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -z ${CUDA_MPS_PIPE_DIRECTORY:-} ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="$rendezvous_dir/pipe" CUDA_MPS_LOG_DIRECTORY="$rendezvous_dir/log"
    mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    env -u CUDA_MPS_ACTIVE_THREAD_PERCENTAGE -u CUDA_MPS_CLIENT_PRIORITY nvidia-cuda-mps-control -d
    started_mps=1
fi
nvidia-cuda-mps-control <<< get_server_list > /dev/null

for role in prefill decode; do
    "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" "$role" "${args[@]}" --exec \
        "${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run --standalone \
        --nproc-per-node "${#devices[@]}" --module "$entry" \
        --shared-role "$role" --pair-store "$rendezvous_dir/store" &
    workers+=("$!")
done
wait -n -p first_exit "${workers[@]}"
for pid in "${workers[@]}"; do
    if [[ $pid != "$first_exit" ]]; then wait "$pid"; fi
done
