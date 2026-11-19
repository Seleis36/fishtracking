#!/usr/bin/env python3
"""Run train/train.py on a DirectML GPU (AMD/Intel/NVIDIA via D3D12) instead of CUDA.

Ultralytics only knows cpu / cuda / mps / xpu / npu. This launcher registers the torch-directml device under
`--device dml` and patches the handful of places that assume CUDA (device lookup, autocast, memory stats, NMS,
pin_memory). Everything else is train.py unchanged:

  .venv-dml/bin/python train/train_dml.py --recipe yolo11n-seg --device dml
  .venv-dml/bin/python train/train_dml.py --recipe yolo11n-seg --device dml --epochs 1 --fraction 0.1   # smoke test

Needs torch==2.4.1 + torch-directml (see .venv-dml). AMP is forced off (DirectML has no autocast).
"""

import contextlib
import copy
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_directml

DML = torch_directml.device()


def _is_dml(x) -> bool:
    return getattr(x, "type", None) == DML.type


class _Backend(SimpleNamespace):
    """Stand-in for torch.cuda: Ultralytics only asks for memory stats and empty_cache."""


_BACKEND = _Backend(
    memory_reserved=lambda *a, **k: 0,
    memory_allocated=lambda *a, **k: 0,
    empty_cache=lambda *a, **k: None,
    get_device_properties=lambda *a, **k: SimpleNamespace(total_memory=0),
    is_available=lambda: True,
    device_count=lambda: 1,
)


def patch_ultralytics() -> None:
    import ultralytics  # noqa: F401  (import first so every `from x import select_device` has bound)
    from ultralytics.utils import torch_utils

    orig_select = torch_utils.select_device
    orig_backend = torch_utils.get_torch_device_backend
    orig_autocast = torch_utils.autocast

    def select_device(device="", *a, **k):
        if _is_dml(device) or str(device).lower() in {"dml", "directml", "privateuseone"}:
            print(f"Using DirectML device: {torch_directml.device_name(0)}", flush=True)
            return DML
        return orig_select(device, *a, **k)

    def get_backend(device):
        return _BACKEND if _is_dml(device) or str(device) in {"dml", "privateuseone"} else orig_backend(device)

    def autocast(enabled, device="cuda", *a, **k):
        if device == DML.type or str(device) == "dml":
            return contextlib.nullcontext()
        return orig_autocast(enabled, device=device, *a, **k)

    # rebind everywhere the originals were imported by name
    for mod in list(sys.modules.values()):
        if mod is None or not getattr(mod, "__name__", "").startswith("ultralytics"):
            continue
        for name, new, old in (
            ("select_device", select_device, orig_select),
            ("get_torch_device_backend", get_backend, orig_backend),
            ("autocast", autocast, orig_autocast),
        ):
            if getattr(mod, name, None) is old:
                setattr(mod, name, new)

    # torchvision has no NMS kernel for the DML backend: run it on the CPU, return indices on the original device
    import torchvision

    orig_nms = torchvision.ops.nms

    def nms(boxes, scores, iou_threshold):
        if _is_dml(boxes.device):
            return orig_nms(boxes.cpu(), scores.cpu(), iou_threshold).to(boxes.device)
        return orig_nms(boxes, scores, iou_threshold)

    torchvision.ops.nms = nms
    torchvision.ops.boxes.nms = nms

    # ops the DML backend crashes or errors on: run them on the CPU and move the result back
    def cpu_fallback(orig):
        def wrapped(inp, *a, **k):
            if torch.is_tensor(inp) and _is_dml(inp.device):
                out = orig(inp.cpu(), *a, **k)
                return tuple(o.to(inp.device) for o in out) if isinstance(out, tuple) else out.to(inp.device)
            return orig(inp, *a, **k)

        return wrapped

    torch.unique = cpu_fallback(torch.unique)
    torch.Tensor.unique = cpu_fallback(torch.Tensor.unique)

    # Loss target assignment (unique / scatter / gather / topk) is the crash-prone part on DirectML and cheap enough
    # on the CPU. The network stays on the GPU; the preds are copied to the CPU for the loss, and autograd carries the
    # gradients back through that copy.
    from ultralytics.nn import tasks

    def to_cpu(x):
        if torch.is_tensor(x):
            return x.cpu() if _is_dml(x.device) else x
        if isinstance(x, dict):
            return {k: to_cpu(v) for k, v in x.items() if k != "img"}
        if isinstance(x, (list, tuple)):
            return type(x)(to_cpu(v) for v in x)
        return x

    def loss(self, batch, preds=None):
        dev = next(self.parameters()).device
        if getattr(self, "criterion", None) is None:
            if _is_dml(dev):
                # Build the criterion from a throwaway CPU copy. Never move the live model: Module.to() between CPU and
                # DirectML replaces the Parameter objects, which would orphan the ones the optimizer holds.
                self.criterion = copy.deepcopy(self).to("cpu").init_criterion()
            else:
                self.criterion = self.init_criterion()
        if preds is None:
            preds = self.forward(batch["img"])
        if _is_dml(dev):
            preds, batch = to_cpu(preds), to_cpu(batch)
        return self.criterion(preds, batch)

    tasks.BaseModel.loss = loss

    # Validation (NMS, mask metrics) and checkpoint writing are small and touch many ops DirectML crashes on, so for the
    # duration of those calls the model, EMA and optimizer state live on the CPU; training itself stays on the GPU.
    from ultralytics.engine import trainer as trainer_mod

    def _opt_to(opt, device):
        for state in opt.state.values():
            for key, val in state.items():
                if torch.is_tensor(val):
                    state[key] = val.to(device)

    def on_cpu(method):
        def wrapped(self, *a, **k):
            if not _is_dml(self.device):
                return method(self, *a, **k)
            # Validate / save from a throwaway CPU copy of the EMA, and move only the optimizer *state*. The live model and
            # the real EMA must never go through Module.to(): CPU <-> DirectML is not shallow-copy compatible, so it swaps
            # the Parameter objects, orphaning the ones the optimizer holds and the tensors ModelEMA.update caches.
            dev, cpu = self.device, torch.device("cpu")
            ema_live = self.ema.ema if self.ema else None
            if self.ema:
                self.ema.ema = copy.deepcopy(ema_live).to(cpu)
            _opt_to(self.optimizer, cpu)
            self.device = cpu
            try:
                return method(self, *a, **k)
            finally:
                self.device = dev
                if self.ema:
                    self.ema.ema = ema_live
                _opt_to(self.optimizer, dev)

        return wrapped

    trainer_mod.BaseTrainer.validate = on_cpu(trainer_mod.BaseTrainer.validate)
    trainer_mod.BaseTrainer.save_model = on_cpu(trainer_mod.BaseTrainer.save_model)

    orig_final_eval = trainer_mod.BaseTrainer.final_eval

    def final_eval(self):
        if _is_dml(self.device):
            self.validator.args.device = "cpu"  # best.pt is validated on the CPU, same reasons as above
        return orig_final_eval(self)

    trainer_mod.BaseTrainer.final_eval = final_eval

    # DirectML segfaults on inference tensors (batchnorm), which torch.inference_mode creates; use no_grad instead
    from torch.autograd import grad_mode

    def _enter(self):
        self._dml_no_grad = torch.no_grad()
        self._dml_no_grad.__enter__()

    def _exit(self, *exc):
        return self._dml_no_grad.__exit__(*exc)

    grad_mode.inference_mode.__enter__ = _enter
    grad_mode.inference_mode.__exit__ = _exit

    # no CUDA, so no pinned-memory staging
    from ultralytics.data import build

    build.PIN_MEMORY = False


def main() -> None:
    patch_ultralytics()
    # force AMP off: DirectML has no autocast / GradScaler (train.py has no --amp flag, so change the default cfg)
    from ultralytics.utils import DEFAULT_CFG

    DEFAULT_CFG.amp = False
    train = Path(__file__).with_name("train.py")
    sys.argv[0] = str(train)
    runpy.run_path(str(train), run_name="__main__")


if __name__ == "__main__":
    main()
