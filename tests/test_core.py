"""Fast unit tests for the pure-logic parts (no model, no video)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from build_dataset import is_rect, session_map, video_of  # noqa: E402
from fishfinder.detector import Detections, merge_tiled, parse_tiles, tile_grid  # noqa: E402
from fishfinder.species import TrackSpeciesVoter  # noqa: E402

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
