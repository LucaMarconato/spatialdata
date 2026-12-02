"""Benchmark the spatial index of points (RFC 3) on real data, against reading without an index.

Run from the repository root:

    python benchmarks/spatial_index_real_data.py --original <store.zarr> --element transcripts \
        --indexed <store.zarr>/points/<name> [...] --out results.json

Each indexed element holds the same points written with ``write_points_with_spatial_index`` (Parquet or Zarr
storage). For the queries with features, three readers: forced tile-major, forced feature-major, and the choice of
RFC 3 ("Reading": the table that reads fewer rows). Each query is run ``--repeats`` times with a fresh reader (the OS page cache is warm
after the first run; the first run is reported separately as ``first``).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dask.dataframe as dd
import numpy as np
import pandas as pd


def _queries(md: Any, categories: list[str], counts: np.ndarray) -> list[dict[str, Any]]:
    lv0 = md.levels[0]
    origin = np.asarray(lv0.origin)
    extent = np.asarray(lv0.tile_size) * np.asarray(lv0.grid_shape)
    center = origin + extent / 2
    order = np.argsort(counts)
    nonzero = order[counts[order] > 0]
    rare = categories[int(nonzero[len(nonzero) // 10])]  # 10th percentile of the expressed features
    common = [categories[int(i)] for i in order[-3:]]
    medium = categories[int(nonzero[len(nonzero) // 2])]

    def box(size: float) -> tuple[np.ndarray, np.ndarray]:
        return center - size / 2, center + size / 2

    return [
        {"name": "small box 200 um, all features, level 0", "box": box(200.0)},
        {"name": "medium box 1000 um, all features, level 0", "box": box(1000.0)},
        {"name": "medium box 1000 um, budget 100k points", "box": box(1000.0), "max_points": 100_000},
        {"name": "whole dataset, budget 100k points", "box": None, "max_points": 100_000},
        {"name": f"whole dataset, rare feature {rare}", "box": None, "features": [rare]},
        {"name": f"whole dataset, median feature {medium}", "box": None, "features": [medium]},
        {"name": "medium box 1000 um, 3 common features", "box": box(1000.0), "features": common},
        {"name": "small box 200 um, 3 common features", "box": box(200.0), "features": common},
    ]


def _baseline(original: Path, element: str, feature_key: str) -> Callable[[dict[str, Any]], int]:
    """Without an index: dask read_parquet of the element, with filters on the box and the features."""
    path = original / "points" / element / "points.parquet"

    def run(q: dict[str, Any]) -> int:
        filters = []
        if q.get("box") is not None:
            lo, hi = q["box"]
            filters += [("x", ">=", lo[0]), ("x", "<=", hi[0]), ("y", ">=", lo[1]), ("y", "<=", hi[1])]
        if q.get("features"):
            filters += [(feature_key, "in", list(q["features"]))]
        # read the data (len() alone would be answered from the Parquet footers)
        pdf = dd.read_parquet(path, columns=["x", "y", feature_key], filters=filters or None).compute()
        if q.get("box") is not None:  # filters prune row groups; rows still need the exact filter
            lo, hi = q["box"]
            pdf = pdf[(pdf.x >= lo[0]) & (pdf.x <= hi[0]) & (pdf.y >= lo[1]) & (pdf.y <= hi[1])]
        if q.get("max_points") and len(pdf) > q["max_points"]:
            # without an index the client reads everything in view and then subsamples
            pdf = pdf.sample(q["max_points"], random_state=0)
        return len(pdf)

    return run


def _indexed(element_path: Path, use_feature_index: bool | None) -> Callable[[dict[str, Any]], int]:
    """``use_feature_index``: True/False forces the table; None lets the reader choose (RFC 3, "Reading")."""
    from spatialdata._io.spatial_index import PointsSpatialIndex

    def run(q: dict[str, Any]) -> int:
        index = PointsSpatialIndex(element_path)
        md = index.metadata
        fk = md.feature_key
        lo, hi = q["box"] if q.get("box") is not None else (None, None)
        budget = None
        if q.get("max_points"):
            s, e = index.tile_ranges(lo, hi, 0)
            n_in_view = int(np.sum(e - s))
            budget = min(1.0, q["max_points"] / max(n_in_view, 1))
        if q.get("features") and use_feature_index and fk is None:
            raise ValueError("no feature index")
        feature_mode = use_feature_index if q.get("features") else False
        df = index.query(
            lo,
            hi,
            budget=budget,
            features=q.get("features"),
            feature_key=fk,
            columns=["x", "y", fk] if fk else ["x", "y"],
            use_feature_index=feature_mode,
        )
        tables = list(index._tables.values())
        run.last_bytes = sum(t.bytes_read for t in tables)  # type: ignore[attr-defined]
        run.last_row_groups = sum(t.row_groups_read for t in tables)  # type: ignore[attr-defined]
        run.last_used = "feature-major" if index.last_used_feature_index else "tile-major"  # type: ignore[attr-defined]
        return len(df)

    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--element", default="transcripts")
    # the indexed points elements (``<store>.zarr/points/<name>``)
    ap.add_argument("--indexed", type=Path, nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("spatial_index_benchmark.json"))
    args = ap.parse_args()

    from spatialdata._io.spatial_index import PointsSpatialIndex

    ref = PointsSpatialIndex(args.indexed[0])
    fk = ref.metadata.feature_key
    cats = ref.categories(fk)
    # number of points per feature, from feature_offsets/0
    s, e = ref.feature_ranges(list(range(len(cats))), 0)
    counts = e - s
    queries = _queries(ref.metadata, cats, counts)

    methods: dict[str, Callable[[dict[str, Any]], int]] = {"no index (dask + filters)": _baseline(args.original, args.element, fk)}
    for p in args.indexed:
        methods[f"{p.name}: tile-major"] = _indexed(p, use_feature_index=False)
        methods[f"{p.name}: feature-major"] = _indexed(p, use_feature_index=True)
        methods[f"{p.name}: auto"] = _indexed(p, use_feature_index=None)

    results = []
    for q in queries:
        for name, fn in methods.items():
            if (name.endswith("feature-major") or name.endswith("auto")) and not q.get("features"):
                continue
            times = []
            n = -1
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                n = fn(q)
                times.append(time.perf_counter() - t0)
            row = {
                "query": q["name"],
                "method": name,
                "n_points": n,
                "first_s": times[0],
                "median_s": float(np.median(times)),
                "bytes_read": getattr(fn, "last_bytes", None),
                "row_groups_read": getattr(fn, "last_row_groups", None),
                "table_used": getattr(fn, "last_used", None),
            }
            print(json.dumps(row), flush=True)
            results.append(row)
    args.out.write_text(json.dumps(results, indent=1))
    print(pd.DataFrame(results).to_string())


if __name__ == "__main__":
    main()
