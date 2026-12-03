#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Start a single-node inference replica pair on an existing CUDA MPS daemon.
set -euo pipefail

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
prefill_percent=${PREFILL_SM_PERCENT:-100}
decode_percent=${DECODE_SM_PERCENT:-100}
for percent in "$prefill_percent" "$decode_percent"; do
    if [[ ! $percent =~ ^([1-9][0-9]?|100)$ ]]; then
        echo "PREFILL_SM_PERCENT and DECODE_SM_PERCENT must be integers from 1 to 100" >&2
        exit 2
    fi
done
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

preferred=${PREFERRED_ROLE:-equal}
case "$preferred" in equal|prefill|decode) ;; *) echo "PREFERRED_ROLE must be equal, prefill or decode" >&2; exit 2;; esac
for role in prefill decode; do
    priority=${CUDA_MPS_CLIENT_PRIORITY:-0}
    if [[ $preferred != equal ]]; then
        priority=1
        if [[ $preferred == "$role" ]]; then priority=0; fi
    fi
    percent=$prefill_percent
    if [[ $role == decode ]]; then percent=$decode_percent; fi
    CUDA_MPS_CLIENT_PRIORITY=$priority CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$percent \
        "${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run --standalone \
        --nproc-per-node "${#devices[@]}" --module examples.inference.shared_prefill_decode "$@" \
        --shared-role "$role" --pair-store "$rendezvous_dir/store" &
    workers+=("$!")
done
wait -n -p first_exit "${workers[@]}"
for pid in "${workers[@]}"; do
    if [[ $pid != "$first_exit" ]]; then wait "$pid"; fi
done
