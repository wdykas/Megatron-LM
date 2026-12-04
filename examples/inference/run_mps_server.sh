#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Serve with a prefill process and a decode engine on every GPU, sharing one copy of
# the weights and of the KV and recurrent-state memory through CUDA MPS.
#
#   bash examples/inference/run_mps_server.sh MODEL_ARGS... \
#       --expert-model-parallel-size EP --inference-dynamic-batching-prefix-caching \
#       [--prefill-expert-model-parallel-size N] [--prefill-priority normal] [--port 5000]
#
# Run once per node. For several nodes set NNODES, NODE_RANK, MASTER_ADDR and
# MASTER_PORT; the prefill and engine jobs rendezvous on MASTER_PORT and MASTER_PORT+1.
# The engine's expert-parallel size divides the total GPU count (several replicas when
# smaller); prefill replicas may use a smaller expert-parallel size that divides it.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
if (( $# == 0 )) || [[ $1 == --help ]]; then
    sed -n '5,16p' "${BASH_SOURCE[0]}"
    exec "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" --help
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

port=${MASTER_PORT:-29500}
store=$rendezvous_dir/store
cd "$repo"
for role in prefill decode; do
    if [[ $role == prefill ]]; then entry=examples/inference/mps_prefill_worker.py
    else entry=examples/inference/launch_inference_server.py; fi
    if (( ${NNODES:-1} > 1 )); then
        topology=(--nnodes="$NNODES" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR" --master-port="$port")
    else
        topology=(--standalone)
    fi
    port=$((port + 1))
    "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_client.py" "$role" "$@" --exec \
        "${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run "${topology[@]}" \
        --nproc-per-node="${#devices[@]}" "$entry" --mps-prefill-store "$store" &
    workers+=("$!")
done
wait -n -p first_exit "${workers[@]}"
for pid in "${workers[@]}"; do
    if [[ $pid != "$first_exit" ]]; then wait "$pid"; fi
done
