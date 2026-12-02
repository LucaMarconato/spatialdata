"""Benchmark the spatial index of shapes and the CSC layer (RFC 4) on real data.

    python benchmarks/spatial_index_shapes_real_data.py --original <store.zarr> --indexed <store.zarr> \
        --shapes cell_boundaries --table table --gene C7 [--sweep-dir <dir>] [--previous <old element>]

- box queries of several sizes, centered on random shapes, with the index and without (read all + filter);
- with ``--sweep-dir``: the same queries on copies of the shapes written with several row-group sizes (bytes read,
  row groups read, time), to choose the row-group size of RFC 4 ("File layout");
- with ``--previous``: the same queries on an element of the previous experimental layout (a global margin instead of
  ``tile_bounds/0``, a part file listed in a Parquet sidecar);
- one gene for all the cells: CSR, CSC.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SIZES = (50.0, 100.0, 300.0, 1000.0)
ROW_GROUP_SIZES = (1_000, 2_500, 5_000, 10_000, 20_000, 40_000, 100_000)


def _time(fn: Callable[[], Any], repeats: int) -> tuple[Any, float, float]:
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, times[0], float(np.median(times))


def _box_stats(index: Any, centers: np.ndarray, size: float) -> dict[str, float]:
    """Mean over the centers of: shapes returned, rows read, bytes read, row groups read, time (fresh reader each)."""
    from spatialdata._io.spatial_index import ShapesSpatialIndex

    n, rows, nbytes, rgs, ts = [], [], [], [], []
    for c in centers:
        lo, hi = c - size / 2, c + size / 2
        idx = ShapesSpatialIndex(index.path, index.table_path)
        t0 = time.perf_counter()
        q = idx.query(lo, hi)
        ts.append(time.perf_counter() - t0)
        s, e = idx.row_ranges(lo, hi)
        n.append(len(q))
        rows.append(int(np.sum(e - s)))
        nbytes.append(idx.table.bytes_read)
        rgs.append(idx.table.row_groups_read)
    return {
        "n_shapes": float(np.mean(n)),
        "rows_read": float(np.mean(rows)),
        "bytes_read": float(np.mean(nbytes)),
        "row_groups_read": float(np.mean(rgs)),
        "median_s": float(np.median(ts)),
    }


def _previous_box_stats(element: Path, centers: np.ndarray, size: float) -> dict[str, float]:
    """The previous experimental layout: the tiles of the box grown by a global margin."""
    import geopandas as gpd
    import shapely
    import zarr

    from spatialdata._io.spatial_index._metadata import LevelGrid
    from spatialdata._io.spatial_index._read import _merge_ranges, _ParquetTable

    attrs = json.loads((element / "zarr.json").read_text())["attributes"]["spatial_index"]
    side = json.loads((element / "spatial_index.parquet.json").read_text())["tables"]["spatial"]
    grid = LevelGrid.from_dict({k: v for k, v in attrs["levels"][0].items() if k != "P"})
    margin = np.asarray(attrs["margin"])
    n, rows, nbytes, rgs, ts = [], [], [], [], []
    for c in centers:
        lo, hi = c - size / 2, c + size / 2
        t0 = time.perf_counter()
        offsets = zarr.open_array(element / "spatial" / "tile_offsets" / "0", mode="r")
        table = _ParquetTable([element / f for f in side["files"]], np.asarray(side["first_row"]))
        tiles = grid.tiles_in_box(lo - margin, hi + margin)
        o = offsets.get_coordinate_selection(np.concatenate([tiles, tiles + 1])).astype(np.int64)
        s, e = _merge_ranges(o[: len(tiles)], o[len(tiles) :])
        t = table.read_ranges(s, e, None)
        gdf = gpd.GeoDataFrame.from_arrow(t)
        gdf = gdf[gdf.intersects(shapely.box(*lo, *hi))]
        ts.append(time.perf_counter() - t0)
        n.append(len(gdf))
        rows.append(int(np.sum(e - s)))
        nbytes.append(table.bytes_read)
        rgs.append(table.row_groups_read)
    return {
        "n_shapes": float(np.mean(n)),
        "rows_read": float(np.mean(rows)),
        "bytes_read": float(np.mean(nbytes)),
        "row_groups_read": float(np.mean(rgs)),
        "median_s": float(np.median(ts)),
    }


def main() -> None:
    import anndata
    import geopandas as gpd
    import pyarrow.parquet as pq
    import shapely
    import zarr

    from spatialdata._io.spatial_index import ShapesSpatialIndex, write_shapes_with_spatial_index

    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--indexed", type=Path, required=True)
    ap.add_argument("--shapes", default="cell_boundaries")
    ap.add_argument("--table", default="table")
    ap.add_argument("--gene", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-centers", type=int, default=20)
    ap.add_argument("--sweep-dir", type=Path, default=None)
    ap.add_argument("--previous", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("spatial_index_shapes_benchmark.json"))
    args = ap.parse_args()

    element = args.indexed / "shapes" / args.shapes
    index = ShapesSpatialIndex(element, args.indexed / "tables" / args.table)
    original_shapes = args.original / "shapes" / args.shapes / "shapes.parquet"
    j = index.var_names.index(args.gene)
    import spatialdata as sd

    shapes = sd.read_zarr(args.indexed, selection=("shapes",))[args.shapes]
    rng = np.random.default_rng(0)
    # centers on random shapes: views of the tissue, not of the empty background
    centers = shapely.get_coordinates(shapely.centroid(shapes.geometry.to_numpy()))[
        rng.choice(len(shapes), args.n_centers, replace=False)
    ]
    results: list[dict[str, Any]] = []

    def emit(row: dict[str, Any]) -> None:
        print(json.dumps(row), flush=True)
        results.append(row)

    f = pq.ParquetFile(element / "spatial" / "shapes.parquet")
    emit(
        {
            "case": "file",
            "bytes": (element / "spatial" / "shapes.parquet").stat().st_size,
            "original_bytes": original_shapes.stat().st_size,
            "n_shapes": f.metadata.num_rows,
            "row_groups": f.metadata.num_row_groups,
            "footer_bytes": f.metadata.serialized_size,
            "tile_size": index.metadata.levels[0].tile_size[0],
            "grid_shape": list(index.metadata.levels[0].grid_shape),
            "fraction_within_tile": index.metadata.extra.get("fraction_within_tile"),
        }
    )

    # --- box queries -------------------------------------------------------------------------------------------
    for size in SIZES:
        emit({"case": f"box {size:g} um", "method": "index (tile_bounds)", **_box_stats(index, centers, size)})
        if args.previous is not None:
            emit(
                {
                    "case": f"box {size:g} um",
                    "method": "previous (global margin)",
                    **_previous_box_stats(args.previous, centers, size),
                }
            )

    def no_index_box(size: float) -> int:
        lo, hi = centers[0] - size / 2, centers[0] + size / 2
        # WKB without a bbox column: no row-group pruning is possible, read everything and filter
        gdf = gpd.read_parquet(original_shapes)
        return int(gdf.intersects(shapely.box(*lo, *hi)).sum())

    for size in (100.0, 1000.0):
        n, first, med = _time(lambda size=size: no_index_box(size), args.repeats)
        emit({"case": f"box {size:g} um", "method": "no index (read all + filter)", "n_shapes": n, "median_s": med})

    # --- row-group size sweep ----------------------------------------------------------------------------------
    if args.sweep_dir is not None:
        args.sweep_dir.mkdir(parents=True, exist_ok=True)
        grid = index.metadata.levels[0]
        for rg in ROW_GROUP_SIZES:
            path = args.sweep_dir / f"rg_{rg}"
            if not (path / "zarr.json").exists() or "spatial_index" not in (path / "zarr.json").read_text():
                write_shapes_with_spatial_index(shapes, path, grid=grid, row_group_rows=rg, overwrite=True)
            sweep = ShapesSpatialIndex(path)
            ff = pq.ParquetFile(path / "spatial" / "shapes.parquet")
            info = {
                "file_bytes": (path / "spatial" / "shapes.parquet").stat().st_size,
                "row_groups": ff.metadata.num_row_groups,
                "footer_bytes": ff.metadata.serialized_size,
            }
            for size in SIZES:
                emit(
                    {
                        "case": f"sweep rg {rg}, box {size:g} um",
                        "row_group_rows": rg,
                        "size": size,
                        **info,
                        **_box_stats(sweep, centers, size),
                    }
                )

    # --- one gene ------------------------------------------------------------------------------------------------
    def gene_csr_no_index() -> int:
        X = anndata.io.read_elem(zarr.open_group(args.original / "tables" / args.table, mode="r")["X"])
        return int((X[:, j] > 0).sum())

    def gene_csc_index() -> int:
        return int((ShapesSpatialIndex(index.path, index.table_path).gene_values(args.gene) > 0).sum())

    def gene_in_view(size: float) -> int:
        idx = ShapesSpatialIndex(index.path, index.table_path)
        lo, hi = centers[0] - size / 2, centers[0] + size / 2
        cells = idx.query(lo, hi)
        return int((idx.gene_values(args.gene, cells["__row__"].to_numpy()) > 0).sum())

    for name, fn, rep in [
        (f"gene {args.gene}, all cells: CSR X (no CSC)", gene_csr_no_index, 1),
        (f"gene {args.gene}, all cells: X_csc", gene_csc_index, args.repeats),
        (f"gene {args.gene}, cells in 300 um box: index + X_csc", lambda: gene_in_view(300.0), args.repeats),
    ]:
        n, first, med = _time(fn, rep)
        emit({"case": name, "n": n, "first_s": first, "median_s": med})

    args.out.write_text(json.dumps(results, indent=1))
    print(pd.DataFrame(results).to_string())


if __name__ == "__main__":
    main()
