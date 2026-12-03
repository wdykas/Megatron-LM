#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Start a single-node inference replica pair on an existing CUDA MPS daemon.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help ]]; then exec "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" --help; fi
if (( $# == 0 )); then
    echo "Usage: bash $0 MEGATRON_ARGS... --prompts PROMPT..." >&2
    exit 2
fi
: "${CUDA_VISIBLE_DEVICES:?Set this to the replica's comma-separated GPU UUIDs}"
: "${CUDA_MPS_PIPE_DIRECTORY:?Set this to the running MPS daemon's pipe directory}"
if [[ ! $CUDA_VISIBLE_DEVICES =~ ^GPU-[[:xdigit:]-]+(,GPU-[[:xdigit:]-]+)*$ ]]; then
    echo "Use physical GPU UUIDs so both clients see the same devices after MPS remapping" >&2
    exit 2
fi
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
nvidia-cuda-mps-control <<< get_server_list > /dev/null

workers=()
rendezvous_dir=$(mktemp -d)
stop_workers() {
    if (( ${#workers[@]} )); then
        kill -TERM "${workers[@]}" 2>/dev/null || true
        wait "${workers[@]}" 2>/dev/null || true
    fi
    rm -f -- "$rendezvous_dir/store"
    rmdir -- "$rendezvous_dir"
}
trap stop_workers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for role in prefill decode; do
    "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" "$role" "$@" --exec \
        "${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run --standalone \
        --nproc-per-node "${#devices[@]}" --module examples.inference.shared_prefill_decode \
        --shared-role "$role" --pair-store "$rendezvous_dir/store" &
    workers+=("$!")
done
wait -n -p first_exit "${workers[@]}"
for pid in "${workers[@]}"; do
    if [[ $pid != "$first_exit" ]]; then wait "$pid"; fi
done
