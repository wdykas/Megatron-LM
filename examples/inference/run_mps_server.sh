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
# MASTER_PORT. Every node runs one torchrun with two workers per GPU, all in one world.
# The engine's expert-parallel size divides the total GPU count (several replicas when
# smaller); prefill replicas may use a smaller expert-parallel size that divides it.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
if (( $# == 0 )) || [[ $1 == --help ]]; then
    sed -n '5,15p' "${BASH_SOURCE[0]}"
    exec "${PYTHON_EXECUTABLE:-python}" "$script_dir/mps_server.py" --help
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

server=
started_mps=0
mps_dir=$(mktemp -d)
stop_server() {
    if [[ -n $server ]]; then
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
    fi
    if (( started_mps )); then nvidia-cuda-mps-control <<< quit || true; fi
    rm -rf -- "$mps_dir"
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ -z ${CUDA_MPS_PIPE_DIRECTORY:-} ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="$mps_dir/pipe" CUDA_MPS_LOG_DIRECTORY="$mps_dir/log"
    mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    env -u CUDA_MPS_ACTIVE_THREAD_PERCENTAGE -u CUDA_MPS_CLIENT_PRIORITY nvidia-cuda-mps-control -d
    started_mps=1
fi
nvidia-cuda-mps-control <<< get_server_list > /dev/null

if (( ${NNODES:-1} > 1 )); then
    topology=(--nnodes="$NNODES" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR"
              --master-port="${MASTER_PORT:-29500}")
else
    topology=(--standalone)
fi
cd "$repo"
"${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run "${topology[@]}" \
    --nproc-per-node=$((2 * ${#devices[@]})) examples/inference/mps_server.py "$@" &
server=$!
wait "$server"
server=
