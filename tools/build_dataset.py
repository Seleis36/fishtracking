#!/usr/bin/env python3
"""Rebuild the shark-tank dataset with a leak-free split.

Why: in the Roboflow exports, consecutive frames of the same video sit in train *and*
valid/test (9-10 of 13-14 videos shared), so validation mAP mostly measures memorisation.
This tool
  1. takes FishFinderInstantSeg v1 as the canonical source (it contains every source frame
     of FishFinder v13; v13 only adds offline-augmented copies, including 90° rotations and
     vertical flips a fixed tank camera never sees),
  2. groups frames by recording *session* (videos filmed minutes apart share fish, light and
     background) or by video. The default "hybrid" keeps whole sessions out of test (strict,
     for the final numbers) but lets val share a session with train (val only drives early
     stopping), which keeps enough data for training with so few sessions,
  3. searches for the group → split assignment that best matches the target ratios while
     keeping every class in train and as many classes as possible in val/test,
  4. optionally un-stretches images: InstantSeg squashed 16:9 frames to 640×640. The true
     aspect ratio is recovered from v13's aspect-preserving "fit within" export of the same
     frame, and the width is scaled back up (height keeps its 640 rows). YOLO labels are
     normalised, so they stay valid unchanged.
Web still images (carang2_PNG, requin_gris1_jpg, ...) are not tank footage: they go to train.
"""

import argparse
import itertools
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")
VIDEO_RE = re.compile(r"^(?P<video>.+?)_(?:mp4|MOV|mov|webm|avi)-(?P<frame>\d+)_jpg$")
SMALL = 32 / 640  # COCO "small" (< 32 px) measured on a 640 image, as a fraction of the side


def frame_key(filename: str) -> str:
    return filename.split(".rf.")[0]


def video_of(key: str) -> str | None:
    m = VIDEO_RE.match(key)
    return m.group("video") if m else None


def session_map(videos: list[str], gap_min: float = 30, img_gap: int = 5) -> dict[str, str]:
    """Merge videos recorded in the same visit: YYYYMMDD_HHMMSS names less than gap_min apart,
    consecutive phone numbers IMG_nnnn (≤ img_gap apart), and the two Clipchamp compilation parts."""
    out, stamped, numbered = {}, [], []
    for v in videos:
        if m := re.fullmatch(r"(\d{8})_(\d{6})", v):
            stamped.append((datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), v))
        elif m := re.fullmatch(r"IMG_(\d+)", v):
            numbered.append((int(m.group(1)), v))
        elif "clipchamp" in v.lower():
            out[v] = "session:clipchamp"
        else:
            out[v] = f"session:{v}"
    stamped.sort()
    for i, (ts, v) in enumerate(stamped):
        if i and (ts - stamped[i - 1][0]).total_seconds() <= gap_min * 60:
            out[v] = out[stamped[i - 1][1]]
        else:
            out[v] = f"session:{ts:%Y%m%d_%H%M}"
    numbered.sort()
    for i, (n, v) in enumerate(numbered):
        out[v] = out[numbered[i - 1][1]] if i and n - numbered[i - 1][0] <= img_gap else f"session:IMG_{n}"
    return out


def read_labels(path: Path) -> list[tuple[int, list[float]]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        v = line.split()
        if v:
            rows.append((int(v[0]), [float(x) for x in v[1:]]))
    return rows


def box_wh(coords: list[float]) -> tuple[float, float]:
    if len(coords) == 4:
        return coords[2], coords[3]
    xs, ys = coords[0::2], coords[1::2]
    return max(xs) - min(xs), max(ys) - min(ys)


def is_rect(coords: list[float]) -> bool:
    """A 'polygon' that is really an axis-aligned box (box labels converted to segmentation format)."""
    if len(coords) == 4:
        return True
    pts = np.round(np.asarray(coords).reshape(-1, 2), 4)
    return len(pts) <= 5 and len(np.unique(pts[:, 0])) <= 2 and len(np.unique(pts[:, 1])) <= 2


def augmentation_score(path: Path) -> tuple[bool, float]:
    """(warped, noise) for spotting Roboflow offline-augmented copies of a frame: a rotation / shear leaves
    black wedges, and salt-and-pepper noise shows as pixels far from their 3×3 median."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    med = cv2.medianBlur(g, 3)
    noise = float(((g.astype(np.int16) - med) > 80).mean() + ((med.astype(np.int16) - g) > 80).mean())
    return bool((g < 8).mean() > 0.03), noise


def jpeg_size(path: Path) -> tuple[int, int]:
    img = cv2.imread(str(path))
    return img.shape[1], img.shape[0]


def score(assign, groups, gcls, gimgs, n_cls, ratios, class_groups, train_base, session_of=None):
    """Lower is better. Hard-ish penalties for class coverage, soft ones for ratios.
    `train_base` = instances from train-only web stills (count for coverage, not for ratios).
    `session_of` (hybrid mode): a session may not have videos both in test and outside test."""
    imgs = np.zeros(3)
    inst = np.zeros((3, n_cls))
    in_test, out_test = set(), set()
    for g, s in zip(groups, assign):
        imgs[s] += gimgs[g]
        inst[s] += gcls[g]
        if session_of:
            (in_test if s == 2 else out_test).add(session_of[g])
    if (imgs[1:] == 0).any() or (in_test & out_test):
        return float("inf")
    pen = 0.0
    total = inst.sum(0)
    present = inst > 0
    present[0] |= train_base > 0
    for c in range(n_cls):
        if total[c] == 0:
            continue
        if not present[0, c]:
            pen += 20  # a class the model never trains on
        if class_groups[c] >= 2 and not (present[1, c] or present[2, c]):
            pen += 5   # a class we could have evaluated but won't
        if class_groups[c] >= 3:
            pen += 2 * (not present[1, c]) + 2 * (not present[2, c])
    pen += 10 * np.abs(imgs / imgs.sum() - ratios).sum()
    frac = inst[:, total > 0] / total[total > 0]
    pen += np.abs(frac - ratios[:, None]).mean() * 3
    # a class the model barely trains on is useless to evaluate: keep ≥ half of each class in train
    train_frac = (inst[0] + train_base) / np.maximum(total + train_base, 1)
    pen += 4 * np.clip(0.5 - train_frac[total >= 10], 0, None).sum()
    return pen


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(root / "Roboflow_export_FishFinderInstantSeg.v1i.yolov8"))
    ap.add_argument("--aspect-ref", default=str(root / "Roboflow_export_FishFinder.v13i.yolov8"),
                    help="aspect-preserving export of the same frames (to un-stretch)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "datasets/shark_tank_v1"))
    ap.add_argument("--group-by", choices=["hybrid", "session", "video"], default="hybrid",
                    help="hybrid: sessions never straddle test, videos may straddle train/val")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    ap.add_argument("--unstretch", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-sessions", nargs="+", default=None, metavar="SESSION",
                    help="force these recording sessions (e.g. 20250916_1206 IMG_8119, as named in the report) into "
                         "test; the search then only splits the remaining groups into train/val")
    ap.add_argument("--remap", nargs="+", default=[], metavar="OLD=NEW",
                    help="merge classes by name, e.g. 'UNKNOWN=Non identifiee' (the OLD class disappears)")
    ap.add_argument("--dedupe", action="store_true",
                    help="the same source frame appears several times: keep the copy with the most labels")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    src_names = yaml.safe_load((src / "data.yaml").read_text())["names"]
    src_names = [src_names[i] for i in sorted(src_names)] if isinstance(src_names, dict) else list(src_names)
    remap = dict(r.split("=", 1) for r in a.remap)
    for old, new in remap.items():
        if old not in src_names or new not in src_names:
            sys.exit(f"--remap {old}={new}: both classes must exist in {src / 'data.yaml'}")
    names = [n for n in src_names if n not in remap]
    cls_map = {i: names.index(remap.get(n, n)) for i, n in enumerate(src_names)}
    n_cls = len(names)

    # ---------------------------------------------------------------- collect
    items = []
    for sub in ("train", "valid", "test"):
        for img in sorted((src / sub / "images").glob("*")):
            key = frame_key(img.name)
            labels = [(cls_map[c], xy) for c, xy in read_labels(src / sub / "labels" / (img.stem + ".txt"))]
            items.append({"img": img, "lbl": src / sub / "labels" / (img.stem + ".txt"), "key": key,
                          "video": video_of(key), "labels": labels})
    keys = Counter(it["key"] for it in items)
    dup = [k for k, n in keys.items() if n > 1]
    if dup and a.dedupe:
        # The same frame uploaded several times: re-imported batches and Roboflow *offline-augmented* copies
        # (rotated/sheared with black wedges, salt-and-pepper noise, brightness/hue shifts). Keep the least
        # processed copy (no warp, least noise), then the most completely labelled one. Ranking by labels and
        # file size alone picked noisy copies on ties (noise inflates JPEG size): 33 frames in shark_tank_v3.
        best_copy = {}
        multi = set(dup)
        for it in items:
            warped, noise = augmentation_score(it["img"]) if it["key"] in multi else (False, 0.0)
            it["augmented"] = warped or noise > 0.002
            rank = (not warped, -round(noise, 3), len(it["labels"]))
            if it["key"] not in best_copy or rank > best_copy[it["key"]][0]:
                best_copy[it["key"]] = (rank, it)
        items = [v[1] for v in best_copy.values()]
        print(f"dedupe: {len(keys) and sum(keys.values()) - len(best_copy)} duplicate copies of {len(dup)} frames "
              f"dropped; {sum(it['augmented'] for it in items)} kept frames only exist as augmented copies")
    elif dup:
        sys.exit(f"duplicate source frames in {src}: {dup[:5]} — expected one copy per frame (no offline augmentation); "
                 f"pass --dedupe to keep the most completely labelled copy")

    videos = sorted({it["video"] for it in items if it["video"]})
    sessions = session_map(videos)
    for it in items:
        if it["video"] is None:
            it["group"], it["web"] = f"web:{it['key']}", True
        else:
            it["group"] = sessions[it["video"]] if a.group_by == "session" else f"video:{it['video']}"
            it["session"] = sessions[it["video"]]
            it["web"] = False

    # ---------------------------------------------------------------- aspect (for --unstretch)
    # All frames of a video share the camera resolution, so the aspect is estimated per video
    # (median over v13 copies — v13's train copies were randomly cropped, so single frames lie),
    # falling back to the recording session (same phone, same visit). Web stills stay as they are.
    if a.unstretch and Path(a.aspect_ref).exists():
        per_video = defaultdict(list)
        for img in Path(a.aspect_ref).glob("*/images/*"):
            if v := video_of(frame_key(img.name)):
                w, h = jpeg_size(img)
                per_video[v].append(w / h)
        per_session = defaultdict(list)
        for v, vals in per_video.items():
            if v in sessions:
                per_session[sessions[v]].extend(vals)
        for it in items:
            v = it["video"]
            src_vals = per_video.get(v) or per_session.get(sessions.get(v)) if v else None
            it["aspect"] = float(np.median(src_vals)) if src_vals else None

    # ---------------------------------------------------------------- split search
    gcls, gimgs, gweb = defaultdict(lambda: np.zeros(n_cls)), Counter(), {}
    for it in items:
        gimgs[it["group"]] += 1
        gweb[it["group"]] = it["web"]
        for c, _ in it["labels"]:
            gcls[it["group"]][c] += 1
    groups = sorted(g for g in gimgs if not gweb[g])
    session_of = ({it["group"]: it["session"] for it in items if not it["web"]}
                  if a.group_by == "hybrid" else None)
    class_groups = np.array([sum(gcls[g][c] > 0 for g in groups) for c in range(n_cls)])
    ratios = np.array(a.ratios) / sum(a.ratios)

    web_cls = sum((gcls[g] for g in gimgs if gweb[g]), np.zeros(n_cls))
    best, best_s = None, float("inf")
    if a.test_sessions:
        # fixed test: those sessions' groups → test, every other group → train or val
        want = {s if s.startswith("session:") else f"session:{s}" for s in a.test_sessions}
        unknown = want - set(sessions.values())
        if unknown:
            sys.exit(f"--test-sessions: unknown session(s) {sorted(unknown)}; known: {sorted(set(sessions.values()))}")
        g_session = {it["group"]: it.get("session") for it in items}
        forced = [g_session[g] in want for g in groups]
        free = [i for i, f in enumerate(forced) if not f]
        tv = ratios[:2] / ratios[:2].sum()
        ratios = np.array([*ratios[:2], 0.0])  # the score's ratio terms then ignore test

        def expand(sub):
            full = [2] * len(groups)
            for i, s in zip(free, sub):
                full[i] = s
            return tuple(full)

        if 2 ** len(free) <= 200_000:
            candidates = (expand(sub) for sub in itertools.product(range(2), repeat=len(free)))
        else:
            rng = random.Random(a.seed)
            candidates = (expand(rng.choices(range(2), weights=tv, k=len(free))) for _ in range(100_000))
    elif 3 ** len(groups) <= 200_000:
        candidates = itertools.product(range(3), repeat=len(groups))
    else:
        rng = random.Random(a.seed)
        candidates = (tuple(rng.choices(range(3), weights=ratios, k=len(groups))) for _ in range(100_000))
    for assign in candidates:
        s = score(assign, groups, gcls, gimgs, n_cls, ratios, class_groups, web_cls, session_of)
        if s < best_s or best is None:
            best, best_s = assign, s
    split_of = {g: SPLITS[s] for g, s in zip(groups, best)}
    for g in gimgs:
        if gweb[g]:
            split_of[g] = "train"

    # ---------------------------------------------------------------- write
    if out.exists():
        if not a.force:
            sys.exit(f"{out} exists (use --force)")
        shutil.rmtree(out)
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
    manifest, unstretched, kept_square = [], 0, 0
    for it in items:
        s = split_of[it["group"]]
        dst_img = out / s / "images" / f"{it['key']}.jpg"
        asp = it.get("aspect")
        if a.unstretch and asp and abs(asp - 1) > 0.02:
            img = cv2.imread(str(it["img"]))
            h, w = img.shape[:2]
            size = (round(h * asp), h) if asp > 1 else (w, round(w / asp))
            cv2.imwrite(str(dst_img), cv2.resize(img, size, interpolation=cv2.INTER_LINEAR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            unstretched += 1
        else:
            shutil.copy2(it["img"], dst_img)
            kept_square += a.unstretch
        (out / s / "labels" / f"{it['key']}.txt").write_text(
            "".join(f"{c} " + " ".join(f"{x:.6g}" for x in xy) + "\n" for c, xy in it["labels"]))
        manifest.append({"image": dst_img.name, "split": s, "group": it["group"], "video": it["video"],
                         "source": str(it["img"].relative_to(src)), "aspect": asp})

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": str(out.resolve()), "train": "train/images", "val": "val/images", "test": "test/images",
         "names": dict(enumerate(names))}, sort_keys=False, allow_unicode=True))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    # ---------------------------------------------------------------- report + checks
    split_groups = {s: {g for g, sp in split_of.items() if sp == s} for s in SPLITS}
    sess = {s: {sessions[m["video"]] for m in manifest if m["split"] == s and m["video"]} for s in SPLITS}
    for s1, s2 in itertools.combinations(SPLITS, 2):
        shared = split_groups[s1] & split_groups[s2]
        assert not shared, f"group leakage between {s1} and {s2}: {shared}"
        v1 = {m["video"] for m in manifest if m["split"] == s1 and m["video"]}
        v2 = {m["video"] for m in manifest if m["split"] == s2 and m["video"]}
        assert not (v1 & v2), f"video leakage between {s1} and {s2}: {v1 & v2}"
    if a.group_by in ("hybrid", "session"):
        assert not (sess["test"] & (sess["train"] | sess["val"])), "session leakage into test"
    shared_train_val = sorted(s.split(":", 1)[1] for s in sess["train"] & sess["val"])

    inst = {s: np.zeros(n_cls, int) for s in SPLITS}
    small = {s: [0, 0] for s in SPLITS}
    rects = Counter()
    nimg = Counter()
    for it in items:
        s = split_of[it["group"]]
        nimg[s] += 1
        for c, coords in it["labels"]:
            inst[s][c] += 1
            w, h = box_wh(coords)
            small[s][0] += (w * h) < SMALL ** 2
            small[s][1] += 1
            rects[s] += is_rect(coords)

    lines = [f"# Split report — {out.name}", "",
             f"- source: `{src.name}` ({len(items)} frames, {len(videos)} videos, "
             f"{len(set(sessions.values()))} sessions, {sum(gweb.values())} web stills → train)",
             f"- grouping: **{a.group_by}** ({len(groups)} tank groups); target ratios {a.ratios}",
             f"- leakage check: **passed** — no video shared between splits"
             + ("; no recording session shared with test" if a.group_by != "video" else "")
             + (f"; val shares session(s) {', '.join(shared_train_val)} with train (val is only used for early "
                "stopping; quote **test** numbers)" if shared_train_val else ""),
             f"- un-stretched: {unstretched} images" + (f" ({kept_square} kept as-is: aspect unknown)" if a.unstretch else "")
             if a.unstretch else "- un-stretched: no (images copied as-is; if the source was a Roboflow 'Stretch' "
                                 "export, use preprocess: stretch)",
             "", "| split | images | instances | small (<32 px @640) | box-only labels | groups |",
             "|---|---|---|---|---|---|"]
    for s in SPLITS:
        gl = ", ".join(sorted(g.split(":", 1)[1] for g in split_groups[s] if not gweb.get(g)))
        extra = " + web stills" if s == "train" and any(gweb.values()) else ""
        lines.append(f"| {s} | {nimg[s]} | {small[s][1]} | {small[s][0] / max(small[s][1], 1):.0%} | "
                     f"{rects[s] / max(small[s][1], 1):.0%} | {gl}{extra} |")
    for sp in SPLITS:
        if rects[sp] / max(small[sp][1], 1) > 0.3:
            lines.append(f"\n> ⚠️ {rects[sp] / small[sp][1]:.0%} of **{sp}** labels are rectangles, not fish outlines: "
                         f"box metrics are valid, mask metrics on {sp} are not. Convert with box-prompted SAM "
                         f"(ROADMAP S3) and audit for unlabelled fish.")
    lines += ["", "| class | train | val | test | tank groups with class |", "|---|---|---|---|---|"]
    missing = []
    for c, n in enumerate(names):
        row = [inst[s][c] for s in SPLITS]
        flag = " ⚠️" if (row[1] == 0 or row[2] == 0) else ""
        if row[1] == 0 and row[2] == 0:
            missing.append(n)
        lines.append(f"| {n}{flag} | {row[0]} | {row[1]} | {row[2]} | {class_groups[c]} |")
    lines += ["", "⚠️ = absent from val or test. With few recording sessions, rare species cannot appear in every "
              "split; film more sessions of them (ROADMAP S3). Classes absent from both val and test: "
              + (", ".join(missing) if missing else "none") + "."]
    (out / "split_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
