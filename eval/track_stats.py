#!/usr/bin/env python3
"""Ground-truth-free tracking and species-stability proxies from a run.py track log.

No annotated tracking clip exists yet (see eval/track_eval.py for the real metrics once one
does), but these proxies already rank trackers and settings on any video:

  new IDs / min        with a roughly constant population, fewer is better (less fragmentation)
  ID churn             new IDs per minute ÷ mean fish on screen — comparable across clips
  short tracks         share of tracks shorter than 1 s (fragments, flickering false positives)
  raw class flicker    per-frame detector class ≠ the track's majority class (what voting must absorb)
  species flips        committed species changes per track after voting (the "epileptic label" issue)
  MaxN per species     max simultaneous fish of a species in one frame — the standard fish-ecology
                       count, robust to the same fish being re-counted after leaving the view

  python eval/track_stats.py runs/clip.parquet [--json runs/clip_stats.json]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(path: str) -> pd.DataFrame:
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0}
    frames = df.groupby("frame")["t"].first().sort_index()
    duration = float(frames.iloc[-1] - frames.iloc[0]) or 1e-9
    dt = float(np.median(np.diff(frames.values))) if len(frames) > 1 else 0.0
    per_track = df.groupby("track_id")
    life = per_track["t"].agg(lambda s: s.max() - s.min()) + dt
    concurrent = df.groupby("frame").size().reindex(frames.index, fill_value=0)

    # detector-level class flicker inside a track
    maj = per_track["raw_class"].agg(lambda s: s.value_counts().idxmax())
    flicker = float((df["raw_class"] != df["track_id"].map(maj)).mean())

    # committed label changes along each track (pending rows ignored)
    flips = []
    for _, g in per_track:
        lab = g.sort_values("frame")["species"].dropna()
        lab = lab[lab != ""]
        flips.append(int((lab.values[1:] != lab.values[:-1]).sum()) if len(lab) > 1 else 0)
    flips = np.array(flips)

    minutes = duration / 60
    labelled = df[df["species"].notna() & (df["species"] != "") & (~df["is_group"].astype(bool))]
    maxn = (labelled.groupby(["frame", "species"]).size().groupby("species").max().sort_values(ascending=False)
            if not labelled.empty else pd.Series(dtype=int))
    return {
        "duration_s": round(duration, 1),
        "processed_frames": int(len(frames)),
        "tracks": int(df["track_id"].nunique()),
        "new_ids_per_min": round(df["track_id"].nunique() / minutes, 2) if minutes > 0 else None,
        "mean_fish_on_screen": round(float(concurrent.mean()), 2),
        "id_churn": round(df["track_id"].nunique() / minutes / max(float(concurrent.mean()), 1e-9), 3)
        if minutes > 0 else None,
        "track_life_s_median": round(float(life.median()), 2),
        "track_life_s_p90": round(float(life.quantile(0.9)), 2),
        "short_tracks_lt_1s": round(float((life < 1.0).mean()), 3),
        "raw_class_flicker": round(flicker, 3),
        "rows_pending": round(float((df["species"].isna() | (df["species"] == "")).mean()), 3),
        "rows_group_label": round(float(df["is_group"].astype(bool).mean()), 3),
        "species_flips_per_track": round(float(flips.mean()), 3),
        "tracks_with_flip": round(float((flips > 0).mean()), 3),
        "maxn": {k: int(v) for k, v in maxn.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", nargs="+", help="track logs (.parquet / .csv) — several to compare")
    ap.add_argument("--json", help="write stats JSON here (for a single log)")
    a = ap.parse_args()
    rows = {Path(p).stem: stats(load(p)) for p in a.tracks}
    keys = [k for k in next(iter(rows.values())) if k != "maxn"]
    width = max(len(n) for n in rows) + 2
    print(f"{'':28s}" + "".join(f"{n:>{width}s}" for n in rows))
    for k in keys:
        print(f"{k:28s}" + "".join(f"{str(r.get(k)):>{width}s}" for r in rows.values()))
    for n, r in rows.items():
        if r.get("maxn"):
            print(f"MaxN [{n}]: " + ", ".join(f"{s}={v}" for s, v in r["maxn"].items()))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rows if len(rows) > 1 else next(iter(rows.values())), indent=2,
                                           ensure_ascii=False))


if __name__ == "__main__":
    main()
