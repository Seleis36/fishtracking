# Training on an AMD RX 6700 with ROCm (WSL2)

Tested setup: Windows 11, WSL2 Ubuntu 22.04, **Radeon RX 6700** (RDNA2, gfx1031), Adrenalin driver 25.10 branch
(`32.0.21045.x`), ROCm 7.2 PyTorch. `yolo11n-seg` at 640 trains at **~3.6 s/epoch** (CPU ~50 s).

## Train

```bash
train/train_rocm.sh --recipe yolo11n-seg --device 0 --workers 8 --name yolo11n-seg-640-rocm
```

[train/train_rocm.sh](train/train_rocm.sh) takes the same arguments as `train/train.py` and only sets the environment:

| Variable | Why |
|---|---|
| `HSA_ENABLE_DXG_DETECTION=1` | use the WSL `/dev/dxg` GPU path |
| `HSA_OVERRIDE_GFX_VERSION=10.3.0` | the RX 6700 (gfx1031) runs the gfx1030 kernels PyTorch ships |
| `ROCPROFILER_REGISTER_ENABLED=0` | rocprofiler aborts on WSL (no KFD sysfs nodes) |
| `HSA_ENABLE_SDMA=0` | no SDMA copy context on RDNA2; without this the model upload segfaults. Copies use compute kernels instead |
| `LD_LIBRARY_PATH=~/rocdxg-patched/lib` | loads the **patched** librocdxg (see below) instead of AMD's stock one |

The first epoch takes 1–1.5 min extra (one-time kernel compilation), then epochs are a few seconds.
Monitor with `tail -f` on your log, or check `runs/train/<name>/results.csv`.

## One-time setup

1. **Python env** (torch first, then the project requirements):
   ```bash
   uv venv --python 3.12 .venv-rocm
   uv pip install --python .venv-rocm/bin/python torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
   uv pip install --python .venv-rocm/bin/python -r requirements.txt
   ```
2. **Dataset**: build it as described in [README.md](README.md) (`tools/build_dataset.py --unstretch`).
3. **AMD's librocdxg** (WSL bridge for ROCm): install the `rocdxg-roct_1.2.2_amd64.deb` from
   <https://github.com/ROCm/librocdxg/releases> (`sudo dpkg -i`). Then add your GPU's PCI id to
   `/opt/rocm/share/rocdxg/dids.conf` (RX 6700 = `0x73DF`; find yours in Windows with
   `Get-CimInstance Win32_VideoController | Select PNPDeviceID`, the `DEV_xxxx` part):
   ```
   0x73DF,10,3,0    # Radeon RX 6700 (Navi22), mapped to gfx1030
   ```
4. **Patched librocdxg** (required for RDNA2, see "Why the patch"). Build it once:
   ```bash
   git clone https://github.com/ROCm/librocdxg.git ~/librocdxg && cd ~/librocdxg
   # apply the one-line change below to include/impl/wddm/device.h
   # Windows SDK headers without installing the SDK (NuGet package, only the "shared" folder is needed):
   mkdir -p ~/winsdk && cd ~/winsdk
   curl -sL -o sdk.nupkg https://api.nuget.org/v3-flatcontainer/microsoft.windows.sdk.cpp/10.0.26100.8249/microsoft.windows.sdk.cpp.10.0.26100.8249.nupkg
   unzip -q sdk.nupkg 'c/Include/10.0.26100.0/shared/*'
   cd ~/librocdxg && mkdir build-rel && cd build-rel
   cmake .. -DCMAKE_BUILD_TYPE=Release -DWIN_SDK="$HOME/winsdk/c/Include/10.0.26100.0/shared"
   make -j8
   mkdir -p ~/rocdxg-patched/lib ~/rocdxg-patched/share/rocdxg
   cp -a librocdxg.so* ~/rocdxg-patched/lib/
   cp /opt/rocm/share/rocdxg/dids.conf ~/rocdxg-patched/share/rocdxg/   # the lib reads <libdir>/../share/rocdxg/dids.conf
   ```

## Why the patch

On RDNA2 the Windows driver reports hardware GPU scheduling as unsupported (`dxdiag` shows
`Hardware Scheduling: DriverSupportState:AlwaysOff`), so librocdxg uses its software-scheduled queue path. There the
driver needs the library to allocate the queue memory and pass its handle with each submit. Stock librocdxg hard-codes
that off, so the driver silently kills the GPU context on the first submit and the first kernel hangs forever.

The fix, in `include/impl/wddm/device.h`:

```diff
-  bool AllocUserQueueMemFromUMD(void) const { return false; }
+  bool AllocUserQueueMemFromUMD(void) const { return shared_dev_->Major() < 11; }
```

(RDNA3/4 keep the old behaviour.) The library's source now lives in `ROCm/rocm-systems`
(`projects/rocr-runtime/libhsakmt/src/dxg`); the same one-liner applies there.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `torch.cuda.is_available()` is False | the `0x…,10,3,0` line is missing from the `dids.conf` next to the library being loaded |
| first GPU operation hangs forever (CPU busy) | the stock librocdxg got loaded: `LD_LIBRARY_PATH` not set, so use `train_rocm.sh` |
| segfault during `model.to(device)` | `HSA_ENABLE_SDMA=0` not set |
| `Warning: Windows driver is old` | harmless on the RDNA2 driver branch |
| `Aborted` / rocprofiler error at startup | `ROCPROFILER_REGISTER_ENABLED=0` not set |

Sanity check without training:

```bash
HSA_ENABLE_DXG_DETECTION=1 HSA_OVERRIDE_GFX_VERSION=10.3.0 ROCPROFILER_REGISTER_ENABLED=0 HSA_ENABLE_SDMA=0 \
LD_LIBRARY_PATH=$HOME/rocdxg-patched/lib .venv-rocm/bin/python -c \
"import torch; x=torch.randn(4096,4096,device='cuda'); print(torch.cuda.get_device_name(0), float((x@x).sum()))"
```

`train/train_dml.py` (DirectML, `.venv-dml`) is a slower fallback that needs no patched library (~21 s/epoch).
