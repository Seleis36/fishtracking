"""Fast unit tests for the pure-logic parts (no model, no video)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from build_dataset import is_rect, session_map, video_of  # noqa: E402
from fishfinder.detector import Detections, merge_tiled, parse_tiles, tile_grid  # noqa: E402
from fishfinder.pipeline import Pipeline  # noqa: E402
from fishfinder.sources import Frame  # noqa: E402
from fishfinder.species import TrackSpeciesVoter  # noqa: E402
from fishfinder.tracker import TrackSmoother  # noqa: E402
from render_tracks import interpolate_gaps, smooth_tracks  # noqa: E402

NAMES = ["Requin gris", "Requin gris de recif", "Lippu rondeau", "Merou"]
GROUPS = {"Requin gris": "carcharhinidae", "Requin gris de recif": "carcharhinidae"}


def voter(**kw):
    return TrackSpeciesVoter(NAMES, groups=GROUPS, group_labels={"carcharhinidae": "Requin sp."}, **kw)


def test_pending_until_min_votes_then_commits():
    v = voter(min_votes=5)
    for f in range(4):
        v.update(1, "Lippu rondeau", 0.8, f)
        assert v.label(1, f).name is None
    v.update(1, "Lippu rondeau", 0.8, 4)
    assert v.label(1, 4).name == "Lippu rondeau"


def test_low_confidence_does_not_vote():
    v = voter(min_votes=1, min_conf=0.3)
    v.update(1, "Merou", 0.2, 0)
    assert v.label(1, 0).name is None


def test_hysteresis_single_outlier_does_not_flip():
    v = voter(min_votes=3)
    for f in range(10):
        v.update(1, "Lippu rondeau", 0.7, f)
        v.label(1, f)
    v.update(1, "Merou", 0.9, 10)
    assert v.label(1, 10).name == "Lippu rondeau"
    assert v.switches(1) == 0


def test_sustained_evidence_switches():
    v = voter(min_votes=3, window=20)
    for f in range(10):
        v.update(1, "Lippu rondeau", 0.7, f)
        v.label(1, f)
    for f in range(10, 40):
        v.update(1, "Merou", 0.8, f)
        lab = v.label(1, f)
    assert lab.name == "Merou" and v.switches(1) == 1


def test_group_fallback_when_species_ambiguous():
    v = voter(min_votes=4, default_threshold=0.8)
    for f in range(10):  # alternates between two grey sharks: species uncertain, group certain
        v.update(1, "Requin gris" if f % 2 else "Requin gris de recif", 0.6, f)
    lab = v.label(1, 9)
    assert lab.is_group and lab.name == "Requin sp."


def test_prune_counts_frames_not_seconds():
    v = voter(forget_after_frames=10)
    v.update(1, "Merou", 0.9, 0)
    v.prune(10)
    assert v.posterior(1) is not None
    v.prune(11)
    assert v.posterior(1) is None


def test_tile_grid_covers_frame_with_overlap():
    tiles = tile_grid(1920, 1080, 2, 2, 0.15)
    assert len(tiles) == 4
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1920
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1080
    assert tiles[0][2] > tiles[1][0]  # horizontal overlap
    assert parse_tiles("2x2") == (2, 2) and parse_tiles("none") is None and parse_tiles("1x1") is None


def _dets(boxes, conf, edge):
    b = np.asarray(boxes, np.float32)
    return Detections(b, np.asarray(conf, np.float32), np.zeros(len(b), int), [None] * len(b),
                      np.asarray(edge, bool))


def test_merge_drops_border_fragment_inside_whole_fish():
    whole = [100, 100, 400, 200]      # shark from the global pass
    fragment = [100, 100, 250, 200]   # the same shark cut by a tile border
    small = [300, 150, 320, 170]      # a small fish in front of the shark (not edge-cut)
    out = merge_tiled(_dets([whole, fragment, small], [0.6, 0.9, 0.5], [False, True, False]))
    kept = {tuple(map(int, b)) for b in out.xyxy}
    assert tuple(whole) in kept and tuple(small) in kept and tuple(fragment) not in kept


def test_session_grouping():
    s = session_map(["20250916_112555", "20250916_112705", "20250916_120632", "IMG_7100", "IMG_7102",
                     "IMG_6725", "premiere-partie-Realisee-avec-Microsoft-Clipchamp_1",
                     "deuxieme-partie-Realisee-avec-Microsoft-Clipchamp_2", "v1"])
    assert s["20250916_112555"] == s["20250916_112705"] != s["20250916_120632"]
    assert s["IMG_7100"] == s["IMG_7102"] != s["IMG_6725"]
    assert s["premiere-partie-Realisee-avec-Microsoft-Clipchamp_1"] == s["deuxieme-partie-Realisee-avec-Microsoft-Clipchamp_2"]
    assert video_of("IMG_7102_MOV-0012_jpg") == "IMG_7102" and video_of("carang2_PNG") is None


def test_rect_label_detection():
    assert is_rect([0.1, 0.1, 0.3, 0.1, 0.3, 0.2, 0.1, 0.2])
    assert not is_rect([0.1, 0.1, 0.3, 0.12, 0.35, 0.2, 0.2, 0.25, 0.1, 0.2])


def test_track_smoother_coasts_confirmed_track_and_damps():
    sm = TrackSmoother(max_coast_frames=3, coast_min_hits=3, coast_damping=0.8, smooth_alpha=0.6, vel_alpha=0.5)
    # 3 real frames moving +10 px/frame in x
    for k in range(3):
        x = 100.0 + 10.0 * k
        poly = np.array([[x, 100], [x + 40, 100], [x + 40, 120], [x, 120]], np.float32)
        d = Detections(np.array([[x, 100, x + 40, 120]], np.float32), np.array([0.8], np.float32),
                       np.array([1]), [poly], np.array([False]))
        out, ids = sm.update(d, np.array([7]), (720, 1280))
        assert ids.tolist() == [7] and not out.predicted[0]

    # 3 missed frames: should coast smoothly forward with damped velocity, marked predicted=True
    xs = []
    for _ in range(3):
        out, ids = sm.update(Detections.empty(), np.zeros(0, int), (720, 1280))
        assert ids.tolist() == [7] and bool(out.predicted[0])
        xs.append(float((out.xyxy[0, 0] + out.xyxy[0, 2]) * 0.5))
        assert out.polygons[0] is not None
    assert xs[0] < xs[1] < xs[2]
    assert (xs[2] - xs[1]) < (xs[1] - xs[0])  # velocity is damped

    # 4th missed frame exceeds max_coast_frames -> stops emitting
    out, ids = sm.update(Detections.empty(), np.zeros(0, int), (720, 1280))
    assert len(ids) == 0


def test_track_smoother_does_not_coast_unconfirmed_or_exiting_track():
    sm = TrackSmoother(max_coast_frames=4, coast_min_hits=3, smooth_alpha=0.6)
    # Only 2 hits -> must not coast
    for k in range(2):
        d = _dets([[200 + 5 * k, 200, 240 + 5 * k, 220]], [0.7], [False])
        sm.update(d, np.array([1]), (720, 1280))
    out, ids = sm.update(Detections.empty(), np.zeros(0, int), (720, 1280))
    assert len(ids) == 0

    # Confirmed track moving off the right edge -> stops coasting at border
    for k in range(3):
        x = 1230.0 + 15.0 * k
        d = _dets([[x, 200, x + 20, 220]], [0.8], [False])
        sm.update(d, np.array([2]), (720, 1280))
    out, ids = sm.update(Detections.empty(), np.zeros(0, int), (720, 1280))
    assert len(ids) == 0


def test_track_smoother_zero_lag_and_jitter_reduction():
    sm = TrackSmoother(max_coast_frames=0, smooth_alpha=0.5, vel_alpha=0.5)
    # Steady velocity: zero lag after initialization
    for k in range(6):
        x = 100.0 + 10.0 * k
        d = _dets([[x, 200, x + 40, 220]], [0.9], [False])
        out, _ = sm.update(d, np.array([1]), (720, 1280))
    cx = float((out.xyxy[0, 0] + out.xyxy[0, 2]) * 0.5)
    assert abs(cx - 170.0) < 0.5

    # Single noisy spike (+20 px) is attenuated by smooth_alpha
    d_noisy = _dets([[160 + 20, 200, 200 + 20, 220]], [0.9], [False])
    out, _ = sm.update(d_noisy, np.array([1]), (720, 1280))
    cx_noisy = float((out.xyxy[0, 0] + out.xyxy[0, 2]) * 0.5)
    assert 185.0 < cx_noisy < 195.0  # attenuated vs raw 200.0


def test_pipeline_does_not_vote_on_coasted_frames():
    class _Det:
        names = {0: "Lippu rondeau"}
        def __call__(self, img):
            return Detections.empty()

    class _Trk:
        def __init__(self):
            self.n = 0
        def update(self, dets, img):
            self.n += 1
            pred = self.n > 3
            return (
                Detections(np.array([[10, 10, 50, 30]], np.float32), np.array([0.85], np.float32),
                           np.array([0]), [None], np.array([False]), np.array([pred])),
                np.array([42]),
            )

    seen_labels = []
    class _Sink:
        def write(self, frame, tracked, ids, labels, names):
            seen_labels.append((bool(tracked.predicted[0]), labels[0].name))
        def close(self):
            pass

    v = voter(min_votes=3)
    frames = [Frame(np.zeros((64, 64, 3), np.uint8), i, i / 10.0) for i in range(6)]
    stats = Pipeline(_Det(), _Trk(), v, [_Sink()]).run(frames)
    assert len(v._tracks[42].obs) == 3  # 3 real frames only; 3 coasted frames did NOT vote
    assert stats.coasted == 3
    assert all(name == "Lippu rondeau" for is_pred, name in seen_labels if is_pred)


def test_render_interpolate_gaps_and_smooth():
    import pandas as pd

    df = pd.DataFrame([
        {"frame": 0, "t": 0.0, "track_id": 1, "species": "Merou", "is_group": False,
         "x1": 100.0, "y1": 50.0, "x2": 140.0, "y2": 70.0, "cx": 120.0, "cy": 60.0, "area": 800.0},
        {"frame": 2, "t": 0.2, "track_id": 1, "species": "Merou", "is_group": False,
         "x1": 120.0, "y1": 50.0, "x2": 160.0, "y2": 70.0, "cx": 140.0, "cy": 60.0, "area": 800.0},
        {"frame": 1, "t": 0.1, "track_id": 2, "species": "Merou", "is_group": False,
         "x1": 300.0, "y1": 50.0, "x2": 340.0, "y2": 70.0, "cx": 320.0, "cy": 60.0, "area": 800.0},
    ])
    filled = interpolate_gaps(df, max_gap_steps=5)
    t1 = filled[filled["track_id"] == 1].sort_values("frame")
    assert t1["frame"].tolist() == [0, 1, 2]
    assert abs(float(t1.iloc[1]["cx"]) - 130.0) < 1e-6

    sm = smooth_tracks(t1, alpha=0.5)
    assert len(sm) == 3
