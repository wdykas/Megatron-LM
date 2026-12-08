#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Serve with a prefill executor and a decode engine in one process per GPU, sharing one
# copy of the weights and of the KV and recurrent-state memory, with prefill (or decode)
# confined to CUDA green contexts over shares of the SMs.
#
#   bash examples/inference/run_green_server.sh MODEL_ARGS... \
#       --expert-model-parallel-size EP --inference-dynamic-batching-prefix-caching \
#       (--coresident-decode-sms N | --coresident-prefill-sms N[,N...])
#       [--prefill-expert-model-parallel-size P] [--port 5000]
#
# Run once per node. For several nodes set NNODES, NODE_RANK, MASTER_ADDR and
# MASTER_PORT. The engine's expert-parallel size divides the total GPU count (several
# replicas when smaller); prefill replicas may use a smaller expert-parallel size that
# divides it.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$script_dir/../.." && pwd)
if (( $# == 0 )) || [[ $1 == --help ]]; then
    sed -n '5,16p' "${BASH_SOURCE[0]}"
    exec "${PYTHON_EXECUTABLE:-python}" "$script_dir/green_server.py" --help
fi
gpus=${GPUS_PER_NODE:-$("${PYTHON_EXECUTABLE:-python}" -c 'import torch; print(torch.cuda.device_count())')}
if (( ${NNODES:-1} > 1 )); then
    topology=(--nnodes="$NNODES" --node-rank="$NODE_RANK" --master-addr="$MASTER_ADDR"
              --master-port="${MASTER_PORT:-29500}")
else
    topology=(--standalone)
fi
cd "$repo"
exec "${PYTHON_EXECUTABLE:-python}" -m torch.distributed.run "${topology[@]}" \
    --nproc-per-node="$gpus" examples/inference/green_server.py "$@"
