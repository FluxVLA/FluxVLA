#!/usr/bin/env bash
# Launch a Native MCore recipe through the single FluxVLA training entry.
#
# Usage: scripts/train_mcore.sh <config> [extra Megatron args...]
# The config selects the model recipe and builds the Megatron argument
# namespace; extra arguments are forwarded by scripts/train.py. Set WORK_DIR
# to choose the output directory (default: work_dirs/mcore/<config stem>).
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONFIG=${1:?usage: scripts/train_mcore.sh <config> [extra Megatron args...]}
shift
CONFIG_NAME=$(basename "${CONFIG}")
WORK_DIR=${WORK_DIR:-${ROOT}/work_dirs/mcore/${CONFIG_NAME%.py}}

MEGATRON_ROOT=${MEGATRON_ROOT:-${ROOT}/../Megatron-LM}
[[ -d "${MEGATRON_ROOT}/megatron" ]] || {
  echo "Set MEGATRON_ROOT to the read-only Megatron-LM checkout: ${MEGATRON_ROOT}" >&2
  exit 2
}

export PYTHONPATH="${ROOT}:${MEGATRON_ROOT}:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"

exec python -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE:-1}" \
  --master_port="${MASTER_PORT:-29500}" \
  "${ROOT}/scripts/train.py" \
  --config "${CONFIG}" \
  --work-dir "${WORK_DIR}" \
  "$@"
