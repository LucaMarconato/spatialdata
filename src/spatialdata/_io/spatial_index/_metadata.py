"""Metadata of the ``spatial_index`` Zarr convention (RFC 3: tiled and multiscale points).

See https://spatialdata-spec.scverse.org/rfcs/0003-tiled-points.html.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

SPATIAL_INDEX_KEY = "spatial_index"
# the version of the specification; the full version ends with the storage format: "0.1.0-draft+parquet"
SPATIAL_INDEX_VERSION = "0.1.0-draft"
SPATIAL_INDEX_SPEC_URL = "https://spatialdata-spec.scverse.org/rfcs/0003-tiled-points.html"
SHAPES_SPATIAL_INDEX_SPEC_URL = "https://spatialdata-spec.scverse.org/rfcs/0004-tiled-shapes.html"
SPATIAL_INDEX_CONVENTION = {
    "name": SPATIAL_INDEX_KEY,
    "spec_url": SPATIAL_INDEX_SPEC_URL,
    "description": "Tiled and multiscale points",
}
SHAPES_SPATIAL_INDEX_CONVENTION = {
    "name": SPATIAL_INDEX_KEY,
    "spec_url": SHAPES_SPATIAL_INDEX_SPEC_URL,
    "description": "Tiled shapes",
}
P_COLUMN = "__spatialdata_p__"
# p = k / 2**16, stored as the uint16 k (RFC 3, "Priority")
P_BITS = 16
P_SCALE = 2.0**P_BITS
P_DTYPE = np.uint16
PARQUET_SIDECAR = "spatial_index.parquet.json"

Storage = Literal["parquet", "zarr"]


def versioned(storage: Storage, version: str = SPATIAL_INDEX_VERSION) -> str:
    """The ``version`` of the metadata: the version of the specification with the storage format as a suffix."""
    return f"{version}+{storage}"


@dataclass(frozen=True)
class LevelGrid:
    """The grid of one level: origin, tile size and number of tiles per axis, and the fraction P of the level."""

    origin: tuple[float, ...]
    tile_size: tuple[float, ...]
    grid_shape: tuple[int, ...]
    # the fraction of the level (RFC 3); None for shapes (RFC 4), which are not sampled
    P: float | None = None

    @property
    def n_tiles(self) -> int:
        return int(np.prod(self.grid_shape))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "origin": [float(v) for v in self.origin],
            "tile_size": [float(v) for v in self.tile_size],
            "grid_shape": [int(v) for v in self.grid_shape],
        }
        if self.P is not None:
            d["P"] = float(self.P)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LevelGrid:
        return cls(
            origin=tuple(float(v) for v in d["origin"]),
            tile_size=tuple(float(v) for v in d["tile_size"]),
            grid_shape=tuple(int(v) for v in d["grid_shape"]),
            P=float(d["P"]) if "P" in d else None,
        )

    def tile_coords(self, coords: np.ndarray) -> np.ndarray:
        """Tile coordinates (n, d) of positions (n, d), clipped to the grid."""
        origin = np.asarray(self.origin, dtype=np.float64)
        tile_size = np.asarray(self.tile_size, dtype=np.float64)
        t = np.floor((coords.astype(np.float64) - origin) / tile_size).astype(np.int64)
        return np.clip(t, 0, np.asarray(self.grid_shape, dtype=np.int64) - 1)

    def tile_ids(self, coords: np.ndarray) -> np.ndarray:
        """C-order tile ids of positions (n, d)."""
        t = self.tile_coords(coords)
        return np.ravel_multi_index(tuple(t.T), self.grid_shape).astype(np.int64)

    def tiles_in_box(self, box_min: np.ndarray, box_max: np.ndarray) -> np.ndarray:
        """Ids (sorted) of the tiles that intersect the closed box [box_min, box_max]."""
        origin = np.asarray(self.origin, dtype=np.float64)
        tile_size = np.asarray(self.tile_size, dtype=np.float64)
        shape = np.asarray(self.grid_shape, dtype=np.int64)
        lo = np.floor((np.asarray(box_min, dtype=np.float64) - origin) / tile_size).astype(np.int64)
        hi = np.floor((np.asarray(box_max, dtype=np.float64) - origin) / tile_size).astype(np.int64)
        if np.any(hi < 0) or np.any(lo >= shape):
            return np.empty(0, dtype=np.int64)
        lo = np.clip(lo, 0, shape - 1)
        hi = np.clip(hi, 0, shape - 1)
        ranges = [np.arange(a, b + 1) for a, b in zip(lo, hi, strict=True)]
        mesh = np.meshgrid(*ranges, indexing="ij")
        ids = np.ravel_multi_index(tuple(m.ravel() for m in mesh), tuple(shape))
        return np.sort(ids.astype(np.int64))


@dataclass(frozen=True)
class SpatialIndexMetadata:
    """The ``spatial_index`` convention attributes of a points (RFC 3) or shapes (RFC 4) element."""

    axes: tuple[str, ...]
    levels: tuple[LevelGrid, ...]
    # the full version, with the storage format as a suffix
    version: str = versioned("parquet")
    # RFC 3: the feature column of the feature-major table (None: no feature-major table)
    feature_key: str | None = None
    # RFC 4 (shapes): the table whose rows are in the order of the shapes
    table: str | None = None
    # Parquet only (RFC 3): the path of the Parquet sidecar, relative to the element
    parquet: str | None = None
    # implementation-specific extras (not in the RFC); kept in a separate key so that they are easy to spot
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_levels(self) -> int:
        return len(self.levels)

    @property
    def L(self) -> int:
        return len(self.levels) - 1

    @property
    def storage(self) -> Storage:
        return self.version.rsplit("+", 1)[1]  # type: ignore[return-value]

    @property
    def is_shapes(self) -> bool:
        return self.levels[0].P is None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"version": self.version, "axes": list(self.axes)}
        if self.feature_key is not None:
            d["feature_key"] = self.feature_key
        d["levels"] = [lvl.to_dict() for lvl in self.levels]
        if self.table is not None:
            d["table"] = self.table
        if self.parquet is not None:
            d["parquet"] = self.parquet
        if self.extra:
            d["spatialdata_extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SpatialIndexMetadata:
        md = cls(
            axes=tuple(d["axes"]),
            levels=tuple(LevelGrid.from_dict(lvl) for lvl in d["levels"]),
            version=d["version"],
            feature_key=d.get("feature_key"),
            table=d.get("table"),
            parquet=d.get("parquet"),
            extra=dict(d.get("spatialdata_extra", {})),
        )
        md.validate()
        return md

    def validate(self) -> None:
        base, _, storage = self.version.partition("+")
        if base != SPATIAL_INDEX_VERSION or storage not in ("parquet", "zarr"):
            raise ValueError(
                f"Unsupported spatial_index version {self.version!r}; expected {SPATIAL_INDEX_VERSION!r} followed by "
                "'+parquet' or '+zarr'."
            )
        if (self.parquet is not None) and storage != "parquet":
            raise ValueError("spatial_index: 'parquet' (the Parquet sidecar) is only allowed in the Parquet format.")
        if len(self.levels) == 0:
            raise ValueError("spatial_index: at least level 0 must be present.")
        d = len(self.axes)
        for lvl in self.levels:
            if not (len(lvl.origin) == len(lvl.tile_size) == len(lvl.grid_shape) == d):
                raise ValueError("spatial_index: origin, tile_size and grid_shape must have one entry per axis.")
        Ps = [lvl.P for lvl in self.levels]
        if all(P is None for P in Ps):
            # shapes (RFC 4): a single level, not sampled
            if len(self.levels) != 1:
                raise ValueError("spatial_index: shapes have a single level.")
            return
        if any(P is None for P in Ps):
            raise ValueError("spatial_index: P must be given for every level (points) or for none (shapes).")
        if Ps[0] != 1.0:
            raise ValueError("spatial_index: P of level 0 must be 1.")
        if any(b >= a for a, b in zip(Ps[:-1], Ps[1:], strict=True)):  # type: ignore[operator]
            raise ValueError("spatial_index: the fractions P must strictly decrease with the level.")
        if self.thresholds()[-1] < 1:
            raise ValueError(f"spatial_index: P of the coarsest level must be at least 2^-16, got {Ps[-1]}.")

    def thresholds(self) -> np.ndarray:
        """P(l) * 2**16, the bounds of k of each level (k < threshold)."""
        return np.asarray([lvl.P for lvl in self.levels], dtype=np.float64) * P_SCALE

    def band_of_k(self, k: np.ndarray) -> np.ndarray:
        """Band of each p = k / 2**16: the largest l with k < P(l) * 2**16."""
        t = self.thresholds()
        return (np.searchsorted(-t, -np.asarray(k, dtype=np.float64), side="left") - 1).astype(np.int64)

    def band_of(self, p: np.ndarray) -> np.ndarray:
        """Band of each p: the largest l with p < P(l)."""
        Ps = np.asarray([lvl.P for lvl in self.levels], dtype=np.float64)
        # number of levels with p < P(l), minus 1 (P(0) = 1 > p always)
        return (np.searchsorted(-Ps, -np.asarray(p, dtype=np.float64), side="left") - 1).astype(np.int64)

    def coarsest_level_for_budget(self, b: float) -> int:
        """The coarsest level l with P(l) >= b (see "Reading with a budget")."""
        level = 0
        for i, lvl in enumerate(self.levels):
            if lvl.P is not None and lvl.P >= b:
                level = i
        return level


def merge_rule(level0: LevelGrid, n_levels: int | None = None) -> list[LevelGrid]:
    """Grids of all levels from the grid of level 0 with the merge rule of RFC 3 and the default rates.

    With ``n_levels=None`` the rule is applied until a single tile remains.
    """
    levels = [level0]
    v0 = float(np.prod(level0.tile_size))
    while n_levels is None or len(levels) < n_levels:
        prev = levels[-1]
        A = [i for i, n in enumerate(prev.grid_shape) if n > 1]
        if not A:
            # a single tile is left: the merge rule stops here
            break
        m = min(prev.tile_size[i] for i in A)
        M = {i for i in A if prev.tile_size[i] < 2 * m}
        tile_size = tuple(s * 2 if i in M else s for i, s in enumerate(prev.tile_size))
        grid_shape = tuple(math.ceil(n / 2) if i in M else n for i, n in enumerate(prev.grid_shape))
        P = v0 / float(np.prod(tile_size))
        levels.append(LevelGrid(prev.origin, tile_size, grid_shape, P))
    return levels
