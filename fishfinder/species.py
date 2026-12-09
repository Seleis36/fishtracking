"""Track-level species decision.

Port of `SpeciesTracker` from PFA_Fish2DTrack/v2/Scripts/fishfinder.py, with these changes:
  * evidence is accumulated as tempered log-likelihoods, giving a real posterior over species
    instead of a ratio of summed confidences;
  * a track stays "pending" until it has enough votes and a confident posterior;
  * switching species needs the new one to beat the current one by a margin (hysteresis);
  * when no single species is confident but its taxonomic group is (e.g. the three grey
    sharks), the group label is shown instead of guessing;
  * lost tracks are forgotten after N *frames* (the old graveyard used wall-clock time, so it
    behaved differently at 5 FPS on a Pi and at 60 FPS on a GPU).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SpeciesLabel:
    name: str | None          # species or group label; None while pending
    posterior: float          # posterior of the displayed label
    is_group: bool = False    # True when falling back to a taxonomic group


@dataclass
class _TrackVotes:
    obs: deque
    current: str | None = None
    last_seen: int = 0
    history: list = field(default_factory=list)  # (frame, label) at each change, for diagnostics


class TrackSpeciesVoter:
    def __init__(
        self,
        class_names: list[str],
        window: int = 40,
        min_votes: int = 5,
        min_conf: float = 0.30,
        temperature: float = 0.5,
        default_threshold: float = 0.60,
        switch_margin: float = 0.25,
        forget_after_frames: int = 90,
        thresholds: dict[str, float] | None = None,
        groups: dict[str, str] | None = None,
        group_labels: dict[str, str] | None = None,
        eps: float = 0.02,
    ):
        self.names = list(class_names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.k = len(self.names)
        self.window, self.min_votes, self.min_conf = window, min_votes, min_conf
        self.temperature, self.default_threshold, self.switch_margin = temperature, default_threshold, switch_margin
        self.forget_after = forget_after_frames
        self.thresholds = thresholds or {}
        self.groups = groups or {}              # species name → group key
        self.group_labels = group_labels or {}  # group key → display label
        self.eps = eps
        self._tracks: dict[int, _TrackVotes] = {}

    @classmethod
    def from_config(cls, cfg, class_names: list[str], fps: float) -> TrackSpeciesVoter:
        v = dict(cfg.species_vote)
        forget_s = v.pop("forget_after_s", 3.0)
        infos = {n: cfg.info(n) for n in class_names}
        return cls(
            class_names,
            forget_after_frames=max(1, round(forget_s * fps)),
            thresholds={n: i.threshold for n, i in infos.items() if i.threshold is not None},
            groups={n: i.group for n, i in infos.items() if i.group},
            group_labels=cfg.groups,
            **v,
        )

    # ---------------------------------------------------------------- updates
    def update(self, track_id: int, class_name: str, conf: float, frame: int) -> None:
        t = self._tracks.get(track_id)
        if t is None:
            t = self._tracks[track_id] = _TrackVotes(obs=deque(maxlen=self.window))
        t.last_seen = frame
        if conf >= self.min_conf and class_name in self.index:
            t.obs.append((self.index[class_name], float(conf)))

    def touch(self, track_id: int, frame: int) -> None:
        """Keep a coasted/predicted track alive without injecting a synthetic species vote."""
        t = self._tracks.get(track_id)
        if t is not None:
            t.last_seen = frame

    def prune(self, frame: int) -> None:
        """Forget tracks unseen for longer than forget_after frames."""
        stale = [tid for tid, t in self._tracks.items() if frame - t.last_seen > self.forget_after]
        for tid in stale:
            del self._tracks[tid]

    # ---------------------------------------------------------------- queries
    def posterior(self, track_id: int) -> np.ndarray | None:
        t = self._tracks.get(track_id)
        if t is None or not t.obs:
            return None
        # Each observation says "class c with probability p", the rest spread evenly (a detector
        # only reports its top class). Tempering keeps 40 correlated frames from being treated as
        # 40 independent witnesses.
        logp = np.zeros(self.k)
        for c, p in t.obs:
            p = min(max(p, self.eps), 1 - self.eps)
            like = np.full(self.k, (1 - p) / max(self.k - 1, 1))
            like[c] = p
            logp += self.temperature * np.log(like)
        logp -= logp.max()
        post = np.exp(logp)
        return post / post.sum()

    def label(self, track_id: int, frame: int | None = None) -> SpeciesLabel:
        t = self._tracks.get(track_id)
        if t is None or len(t.obs) < self.min_votes:
            return SpeciesLabel(None, 0.0)
        post = self.posterior(track_id)
        top = int(post.argmax())
        top_name, top_p = self.names[top], float(post[top])
        need = self.thresholds.get(top_name, self.default_threshold)

        if t.current is None or t.current not in self.index:
            if top_p >= need:
                self._set(t, top_name, frame)
        elif top_name != t.current:
            cur_p = float(post[self.index[t.current]])
            if top_p >= need and top_p - cur_p >= self.switch_margin:
                self._set(t, top_name, frame)

        if t.current is not None:
            return SpeciesLabel(t.current, float(post[self.index[t.current]]))

        # Taxonomic fallback: confident about the group, not the species
        group = self.groups.get(top_name)
        if group:
            gp = float(sum(post[self.index[n]] for n, g in self.groups.items() if g == group and n in self.index))
            if gp >= self.default_threshold:
                return SpeciesLabel(self.group_labels.get(group, group), gp, is_group=True)
        return SpeciesLabel(None, top_p)

    def switches(self, track_id: int) -> int:
        """Number of committed species changes after the first decision."""
        t = self._tracks.get(track_id)
        return max(0, len(t.history) - 1) if t else 0

    @staticmethod
    def _set(t: _TrackVotes, name: str, frame: int | None) -> None:
        t.current = name
        t.history.append((frame, name))
