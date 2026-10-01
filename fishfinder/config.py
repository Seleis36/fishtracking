"""Load a tank config (configs/*.yaml) and resolve species metadata by class name."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_COLOR = (200, 200, 200)
PENDING_COLOR = (120, 120, 120)


@dataclass
class SpeciesInfo:
    name: str
    alias: str
    group: str | None = None
    color: tuple[int, int, int] = DEFAULT_COLOR
    threshold: float | None = None


@dataclass
class TankConfig:
    path: Path
    raw: dict
    species: dict[str, SpeciesInfo] = field(default_factory=dict)
    groups: dict[str, str] = field(default_factory=dict)

    @property
    def detector(self) -> dict:
        return self.raw.get("detector", {})

    @property
    def tracker(self) -> dict:
        return self.raw.get("tracker", {})

    @property
    def species_vote(self) -> dict:
        return self.raw.get("species_vote", {})

    def resolve(self, rel: str | None) -> str | None:
        """Resolve a path relative to the config file (absolute paths pass through)."""
        if rel is None:
            return None
        p = Path(rel).expanduser()
        return str(p if p.is_absolute() else (self.path.parent / p).resolve())

    def info(self, class_name: str) -> SpeciesInfo:
        """Metadata for a model class name; unknown names get a neutral default."""
        return self.species.get(class_name) or SpeciesInfo(name=class_name, alias=class_name)

    def group_label(self, group: str | None) -> str | None:
        return self.groups.get(group) if group else None


def load_config(path: str | Path) -> TankConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    species = {}
    for name, meta in (raw.get("species") or {}).items():
        meta = meta or {}
        species[name] = SpeciesInfo(
            name=name,
            alias=meta.get("alias") or name,
            group=meta.get("group"),
            color=tuple(meta.get("color") or DEFAULT_COLOR),
            threshold=meta.get("threshold"),
        )
    return TankConfig(path=path, raw=raw, species=species, groups=raw.get("groups") or {})
