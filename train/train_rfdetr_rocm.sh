#!/usr/bin/env bash
# RF-DETR teacher training on the AMD RX 6700 (ROCm, WSL2). Same arguments as train/train_rfdetr.py.
# Environment: see train/train_rocm.sh. Example:
#   train/train_rfdetr_rocm.sh --data datasets/shark_tank_v3 --out runs/rfdetr/seg_m_v3
#
# Needs .venv-rocm (torch rocm7.2) and the patched librocdxg in ~/rocdxg-patched (source + fix:
# ~/librocdxg, ~/librocdxg-rdna2-fix.patch). The stock AMD librocdxg hangs on RDNA2 because it never hands the
# Windows driver a user-queue allocation on the software-scheduled path.
#
#   HSA_ENABLE_DXG_DETECTION   use the WSL /dev/dxg path
#   HSA_OVERRIDE_GFX_VERSION   gfx1031 (RX 6700) runs the gfx1030 kernels PyTorch ships
#   ROCPROFILER_REGISTER_ENABLED=0   rocprofiler aborts on WSL (no KFD sysfs nodes)
#   HSA_ENABLE_SDMA=0          RDNA2 has no SDMA context under librocdxg; copies use compute kernels instead
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HSA_ENABLE_DXG_DETECTION=1
export HSA_OVERRIDE_GFX_VERSION=10.3.0
export ROCPROFILER_REGISTER_ENABLED=0
export HSA_ENABLE_SDMA=0
export LD_LIBRARY_PATH="$HOME/rocdxg-patched/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$here/../.venv-rocm/bin/python" -u "$here/train_rfdetr.py" "$@"
