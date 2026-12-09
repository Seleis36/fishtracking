"""Detector wrapper: one code path for every backend Ultralytics can load.

`YOLO(path)` accepts a .pt, an .onnx file, an NCNN export directory (``*_ncnn_model/``) or a
Hailo export directory (``*_hailo_model/``), so the same Detector runs on a desktop, on a
Pi 5 CPU and on a Pi 5 + AI HAT+.

Two things here fix problems found in the prior code:
  * ``preprocess`` must match how the training images were resized. Raw Roboflow
    "Stretch" exports squash 16:9 frames to 640×640; feeding letterboxed frames to such a
    model (as fishfinder.py did) shows it fish with the wrong shape.
  * ``tiles`` runs SAHI-style tiling so small fish are seen at a higher effective
    resolution, plus an optional global pass so large sharks are not cut in pieces.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detections:
    xyxy: np.ndarray        # (N, 4) float32, frame pixels
    conf: np.ndarray        # (N,) float32
    cls: np.ndarray         # (N,) int, index into Detector.names
    polygons: list          # per detection: (K, 2) float32 outline in frame pixels (mask or OBB), or None
    edge_cut: np.ndarray    # (N,) bool, touches an interior tile border (possibly truncated)
    predicted: np.ndarray | None = None  # (N,) bool, True when coasted/predicted by tracker across a short gap

    def __post_init__(self) -> None:
        if self.predicted is None:
            self.predicted = np.zeros(len(self.conf), bool)

    def __len__(self) -> int:
        return len(self.conf)

    @staticmethod
    def empty() -> Detections:
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, int), [],
                          np.zeros(0, bool), np.zeros(0, bool))

    @staticmethod
    def concat(items: list[Detections]) -> Detections:
        items = [d for d in items if len(d)]
        if not items:
            return Detections.empty()
        return Detections(
            np.concatenate([d.xyxy for d in items]).astype(np.float32),
            np.concatenate([d.conf for d in items]).astype(np.float32),
            np.concatenate([d.cls for d in items]).astype(int),
            [p for d in items for p in d.polygons],
            np.concatenate([d.edge_cut for d in items]),
            np.concatenate([d.predicted for d in items]),
        )

    def select(self, idx) -> Detections:
        idx = np.asarray(idx, dtype=int)
        return Detections(self.xyxy[idx], self.conf[idx], self.cls[idx], [self.polygons[i] for i in idx],
                          self.edge_cut[idx], self.predicted[idx])

    def centroids(self) -> np.ndarray:
        """Outline centroid when available (steadier than the box centre for curved fish), else box centre."""
        out = np.column_stack([(self.xyxy[:, 0] + self.xyxy[:, 2]) / 2, (self.xyxy[:, 1] + self.xyxy[:, 3]) / 2])
        for i, poly in enumerate(self.polygons):
            if poly is not None and len(poly) >= 3:
                m = cv2.moments(poly.astype(np.float32))
                if m["m00"] > 1e-6:
                    out[i] = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        return out

    def areas(self) -> np.ndarray:
        """Outline area in pixels when available, else box area."""
        out = (self.xyxy[:, 2] - self.xyxy[:, 0]) * (self.xyxy[:, 3] - self.xyxy[:, 1])
        for i, poly in enumerate(self.polygons):
            if poly is not None and len(poly) >= 3:
                out[i] = abs(cv2.contourArea(poly.astype(np.float32)))
        return out


def parse_tiles(spec) -> tuple[int, int] | None:
    """'2x2' → (2, 2); None / '' / 'none' / '1x1' → None."""
    if spec in (None, "", "none", "None", "1x1"):
        return None
    if isinstance(spec, (tuple, list)):
        nx, ny = spec
    else:
        nx, ny = (int(v) for v in str(spec).lower().split("x"))
    return (nx, ny) if nx * ny > 1 else None


def parse_imgsz(v) -> int | tuple[int, int]:
    """640 → 640 (square); '384x640' / [384, 640] → (384, 640) as (H, W), e.g. for a 16:9 rectangular export."""
    if isinstance(v, str):
        v = [int(x) for x in v.lower().split("x")] if "x" in v.lower() else int(v)
    if isinstance(v, (list, tuple)):
        return int(v[0]) if len(v) == 1 else (int(v[0]), int(v[1]))
    return int(v)


def tile_grid(w: int, h: int, nx: int, ny: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles (x0, y0, x1, y1) covering a w×h frame."""
    tw = int(np.ceil(w / (nx - (nx - 1) * overlap)))
    th = int(np.ceil(h / (ny - (ny - 1) * overlap)))
    xs = np.linspace(0, w - tw, nx).round().astype(int) if nx > 1 else [0]
    ys = np.linspace(0, h - th, ny).round().astype(int) if ny > 1 else [0]
    return [(int(x), int(y), int(x) + tw, int(y) + th) for y in ys for x in xs]


def _box_nms(xyxy: np.ndarray, conf: np.ndarray, iou: float) -> np.ndarray:
    """Class-agnostic greedy NMS; returns kept indices sorted by confidence."""
    order = np.argsort(-conf)
    keep = []
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix1 = np.maximum(xyxy[i, 0], xyxy[rest, 0])
        iy1 = np.maximum(xyxy[i, 1], xyxy[rest, 1])
        ix2 = np.minimum(xyxy[i, 2], xyxy[rest, 2])
        iy2 = np.minimum(xyxy[i, 3], xyxy[rest, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        ious = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[ious <= iou]
    return np.asarray(keep, dtype=int)


def merge_tiled(d: Detections, iou: float = 0.5, contained: float = 0.6) -> Detections:
    """Merge global-pass and tile detections.

    1. Class-agnostic NMS (a fish seen in two tiles may get two different classes).
    2. Drop tile detections cut by an interior tile border when most of their area lies inside
       another kept box: that is a fragment of a fish that is detected whole elsewhere. The test
       is containment of the *fragment*, so a small fish in front of a large shark survives.
    """
    if not len(d):
        return d
    d = d.select(_box_nms(d.xyxy, d.conf, iou))
    if not d.edge_cut.any():
        return d
    area = (d.xyxy[:, 2] - d.xyxy[:, 0]) * (d.xyxy[:, 3] - d.xyxy[:, 1])
    drop = np.zeros(len(d), bool)
    for i in np.flatnonzero(d.edge_cut):
        others = np.flatnonzero(~drop & (np.arange(len(d)) != i))
        if not others.size:
            continue
        ix1 = np.maximum(d.xyxy[i, 0], d.xyxy[others, 0])
        iy1 = np.maximum(d.xyxy[i, 1], d.xyxy[others, 1])
        ix2 = np.minimum(d.xyxy[i, 2], d.xyxy[others, 2])
        iy2 = np.minimum(d.xyxy[i, 3], d.xyxy[others, 3])
        inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
        if (inter / (area[i] + 1e-9)).max() > contained:
            drop[i] = True
    return d.select(np.flatnonzero(~drop))


def rfdetr_sidecar(model: str):
    """`x.pt` is an RF-DETR checkpoint when `x.yaml` next to it declares `arch: rfdetr-*`."""
    from pathlib import Path

    p = Path(str(model))
    meta = p.with_suffix(".yaml")
    if p.suffix != ".pt" or not meta.exists():
        return None
    import yaml

    d = yaml.safe_load(meta.read_text()) or {}
    return d if str(d.get("arch", "")).startswith("rfdetr") else None


class RFDETRModel:
    """Minimal YOLO-like facade (names / task / ckpt_path) over a Roboflow RF-DETR checkpoint.

    RF-DETR resizes internally (square, `resolution` px) and needs no NMS; masks come back at frame
    resolution and are turned into outlines like Ultralytics' `masks.xy`.
    """

    _VARIANTS = {"rfdetr-seg-nano": "RFDETRSegNano", "rfdetr-seg-small": "RFDETRSegSmall",
                 "rfdetr-seg-medium": "RFDETRSegMedium", "rfdetr-seg-large": "RFDETRSegLarge",
                 "rfdetr-nano": "RFDETRNano", "rfdetr-small": "RFDETRSmall", "rfdetr-medium": "RFDETRMedium",
                 "rfdetr-base": "RFDETRBase", "rfdetr-large": "RFDETRLarge"}

    def __init__(self, path: str, meta: dict):
        import rfdetr

        cls = getattr(rfdetr, self._VARIANTS[meta["arch"]])
        kw = {"pretrain_weights": str(path), "num_classes": int(meta["num_classes"])}
        if meta.get("resolution"):
            kw["resolution"] = int(meta["resolution"])
        # trust_checkpoint: Roboflow checkpoints pickle an argparse Namespace; only load files you trained
        self.net = cls(trust_checkpoint=True, **kw)
        self.ckpt_path = str(path)
        self.names = dict(enumerate(meta["names"]))
        self.task = "segment" if "seg" in meta["arch"] else "detect"
        self.resolution = self.net.model_config.resolution

    def predict(self, image_bgr: np.ndarray, conf: float, shape=None, dedupe_iou: float = 0.8):
        """shape: (H, W) network input, each a multiple of patch_size × num_windows (24 for seg-small);
        None = the training resolution (square). A 16:9 shape like (432, 768) avoids squashing the frame."""
        d = self.net.predict(np.ascontiguousarray(image_bgr[:, :, ::-1]), threshold=conf, shape=shape,
                             include_source_image=False)
        if d is None or not len(d):
            return Detections.empty()
        xyxy = np.asarray(d.xyxy, np.float32)
        score = np.asarray(d.confidence, np.float32)
        cls = np.asarray(d.class_id, int)
        # DETR top-k is over (query, class) pairs, so one fish can come out twice with two classes.
        # Keep the best label per near-identical box (Ultralytics' NMS also gives one label per box).
        keep = _box_nms(xyxy, score, dedupe_iou)
        polygons = []
        for i in keep:
            poly = None
            if d.mask is not None:
                cs, _ = cv2.findContours(d.mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cs:
                    poly = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
            polygons.append(poly)
        return Detections(xyxy[keep], score[keep], cls[keep], polygons, np.zeros(len(keep), bool))


class Detector:
    def __init__(
        self,
        model: str,
        imgsz: int | str | tuple | None = None,
        conf: float = 0.25,
        iou: float = 0.5,
        preprocess: str = "letterbox",
        tiles=None,
        tile_overlap: float = 0.15,
        global_pass: bool = True,
        tile_max_obj: float = 0.25,
        max_det: int = 300,
        device: str | None = None,
        task: str | None = None,
    ):
        meta = rfdetr_sidecar(model)
        self.backend = "rfdetr" if meta else "ultralytics"
        if meta:
            self.model = RFDETRModel(model, meta)
            preprocess = "native"  # RF-DETR resizes internally (no letterbox); default input = training resolution
            imgsz = self.model.resolution if imgsz is None else imgsz
        else:
            imgsz = 640 if imgsz is None else imgsz
            from ultralytics import YOLO

            if preprocess not in ("letterbox", "stretch"):
                raise ValueError(f"preprocess must be 'letterbox' or 'stretch', got {preprocess!r}")
            self.model = YOLO(model, task=task)
        self.names: dict[int, str] = dict(self.model.names)
        self.task = self.model.task
        self.imgsz = parse_imgsz(imgsz)
        self.conf, self.iou, self.max_det, self.device = conf, iou, max_det, device
        self.preprocess = preprocess
        self.tiles = parse_tiles(tiles)
        self.tile_overlap = tile_overlap
        self.global_pass = global_pass
        # Scale-aware fusion: with a global pass, tiles are only trusted for objects smaller than this
        # fraction of the tile — large fish come from the global pass (zoomed-in sharks cause false positives)
        self.tile_max_obj = tile_max_obj if global_pass else None

    @classmethod
    def from_config(cls, cfg, **overrides) -> Detector:
        d = dict(cfg.detector)
        if rfdetr_sidecar(overrides.get("model") or cfg.resolve(d.get("model"))) and overrides.get("imgsz") is None:
            d.pop("imgsz", None)  # the config's YOLO imgsz does not apply; use the checkpoint's resolution
        d.update({k: v for k, v in overrides.items() if v is not None})
        d["model"] = cfg.resolve(d["model"]) if not overrides.get("model") else d["model"]
        keys = ("model", "imgsz", "conf", "iou", "preprocess", "tiles", "tile_overlap", "global_pass",
                "tile_max_obj", "max_det", "device", "task")
        return cls(**{k: d[k] for k in keys if k in d})

    @property
    def passes_per_frame(self) -> int:
        return 1 if not self.tiles else self.tiles[0] * self.tiles[1] + int(self.global_pass)

    def warmup(self, shape=(720, 1280, 3), n: int = 2) -> None:
        dummy = np.zeros(shape, np.uint8)
        for _ in range(n):
            self(dummy)

    def __call__(self, image: np.ndarray) -> Detections:
        if not self.tiles:
            return self._predict(image)
        h, w = image.shape[:2]
        parts = [self._predict(image)] if self.global_pass else []
        m = 2.0  # px tolerance for "touches the tile border"
        for x0, y0, x1, y1 in tile_grid(w, h, *self.tiles, self.tile_overlap):
            d = self._predict(image[y0:y1, x0:x1])
            if self.tile_max_obj and len(d):
                bw, bh = d.xyxy[:, 2] - d.xyxy[:, 0], d.xyxy[:, 3] - d.xyxy[:, 1]
                d = d.select(np.flatnonzero((bw <= self.tile_max_obj * (x1 - x0)) & (bh <= self.tile_max_obj * (y1 - y0))))
            if not len(d):
                continue
            d.xyxy += (x0, y0, x0, y0)
            d.polygons = [None if p is None else p + (x0, y0) for p in d.polygons]
            b = d.xyxy
            d.edge_cut = (((b[:, 0] <= x0 + m) & (x0 > 0)) | ((b[:, 2] >= x1 - m) & (x1 < w))
                          | ((b[:, 1] <= y0 + m) & (y0 > 0)) | ((b[:, 3] >= y1 - m) & (y1 < h)))
            parts.append(d)
        return merge_tiled(Detections.concat(parts), iou=self.iou)

    def _predict(self, image: np.ndarray) -> Detections:
        if self.backend == "rfdetr":
            sz = self.imgsz
            shape = None if sz == self.model.resolution else (sz if isinstance(sz, tuple) else (sz, sz))
            return self.model.predict(image, self.conf, shape=shape)
        h, w = image.shape[:2]
        sx = sy = 1.0
        th, tw = self.imgsz if isinstance(self.imgsz, tuple) else (self.imgsz, self.imgsz)
        if self.preprocess == "stretch" and (w, h) != (tw, th):
            sx, sy = w / tw, h / th
            image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA)
        r = self.model.predict(image, imgsz=list(self.imgsz) if isinstance(self.imgsz, tuple) else self.imgsz, conf=self.conf, iou=self.iou, max_det=self.max_det,
                               device=self.device, verbose=False)[0]
        scale = np.array([sx, sy], np.float32)
        if getattr(r, "obb", None) is not None and len(r.obb):
            corners = r.obb.xyxyxyxy.cpu().numpy().astype(np.float32) * scale
            xyxy = np.concatenate([corners.min(1), corners.max(1)], 1)
            polygons = list(corners)
            conf, cls = r.obb.conf.cpu().numpy(), r.obb.cls.cpu().numpy()
        elif r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32) * np.tile(scale, 2)
            conf, cls = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()
            if r.masks is not None:
                polygons = [p.astype(np.float32) * scale if len(p) else None for p in r.masks.xy]
            else:
                polygons = [None] * len(conf)
        else:
            return Detections.empty()
        return Detections(xyxy.astype(np.float32), conf.astype(np.float32), cls.astype(int), polygons,
                          np.zeros(len(conf), bool))


class CachedDetector:
    """Wraps a Detector and memoises detections per frame index on disk.

    Tracker / vote ablations then re-run in seconds: the detector (the expensive part) runs once
    per clip. The cache is tied to the detector settings; a mismatch is refused, not silently reused.
    """

    def __init__(self, detector: Detector, path: str):
        import pickle
        from pathlib import Path

        self.detector, self.path, self._pickle = detector, Path(path), pickle
        self.key = {"model": str(detector.model.ckpt_path or ""), "imgsz": detector.imgsz, "conf": detector.conf,
                    "iou": detector.iou, "preprocess": detector.preprocess, "tiles": detector.tiles,
                    "tile_overlap": detector.tile_overlap, "global_pass": detector.global_pass,
                    "tile_max_obj": detector.tile_max_obj}
        self.cache, self.hits, self.misses = {}, 0, 0
        if self.path.exists():
            blob = pickle.loads(self.path.read_bytes())
            if blob["key"] != self.key:
                raise ValueError(f"{self.path} was made with different detector settings:\n"
                                 f"  cache: {blob['key']}\n  now:   {self.key}")
            self.cache = blob["dets"]

    def __getattr__(self, name):
        return getattr(self.detector, name)

    def __call__(self, image):
        return self.detector(image)

    def for_frame(self, frame) -> Detections:
        d = self.cache.get(frame.index)
        if d is None:
            d = self.cache[frame.index] = self.detector(frame.image)
            self.misses += 1
        else:
            self.hits += 1
        return d

    def save(self) -> None:
        if self.misses:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(self._pickle.dumps({"key": self.key, "dets": self.cache}))
