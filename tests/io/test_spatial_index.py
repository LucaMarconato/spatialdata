from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import zarr

from spatialdata import SpatialData, build_points_spatial_index, read_points_spatial_index, read_zarr
from spatialdata._io.spatial_index import P_COLUMN, LevelGrid, SpatialIndexMetadata, merge_rule
from spatialdata.models import PointsModel


def _points(n: int = 20_000, n_genes: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # a dense blob and a uniform background
    blob = rng.normal(loc=[300, 200], scale=30, size=(n // 2, 2))
    bg = rng.uniform([0, 0], [1000, 600], size=(n - n // 2, 2))
    xy = np.vstack([blob, bg]).clip([0, 0], [999.9, 599.9])
    # genes with very different abundances
    w = 1.0 / np.arange(1, n_genes + 1) ** 1.5
    genes = rng.choice([f"g{i}" for i in range(n_genes)], size=n, p=w / w.sum())
    return pd.DataFrame(
        {
            "x": xy[:, 0].astype(np.float32),
            "y": xy[:, 1].astype(np.float32),
            "z": rng.uniform(0, 10, n).astype(np.float32),
            "gene": pd.Categorical(genes),
            "cell_id": rng.integers(0, 100, n).astype(str),
            "qv": rng.uniform(20, 40, n).astype(np.float32),
        }
    )


@pytest.fixture
def sdata_path(tmp_path):
    df = _points()
    points = PointsModel.parse(df, coordinates={"x": "x", "y": "y", "z": "z"}, feature_key="gene", npartitions=4)
    sdata = SpatialData(points={"transcripts": points})
    path = tmp_path / "data.zarr"
    sdata.write(path)
    return path, df


def test_merge_rule_example():
    # the anisotropic example of RFC 3, axes (z, y, x)
    lv0 = LevelGrid((0.0, 0.0, 0.0), (1.0, 10.0, 100.0), (10, 10, 10), 1.0)
    levels = merge_rule(lv0)
    assert [lv.tile_size for lv in levels][-1] == (16.0, 160.0, 1600.0)
    assert [lv.grid_shape for lv in levels][4] == (1, 5, 10)
    assert len(levels) == 11
    SpatialIndexMetadata(axes=("z", "y", "x"), levels=tuple(levels)).validate()


@pytest.mark.parametrize("storage", ["parquet", "zarr"])
def test_build_and_query(sdata_path, storage):
    path, df = sdata_path
    sdata = read_zarr(path)
    index = build_points_spatial_index(
        sdata,
        "transcripts",
        storage=storage,
        target_points_per_tile=500,
        rows_per_bucket=3_000,
        row_group_min_rows=1_000,
        zarr_chunk_length=256,
    )
    md = index.metadata
    assert md.levels[0].P == 1.0
    assert md.n_levels > 1
    assert md.feature_key == "gene"
    assert md.version == f"0.1.0-draft+{storage}" and md.storage == storage

    # the element reads as a normal points element, with every point once and the column p
    sdata2 = read_zarr(path)
    pts = sdata2["transcripts"].compute()
    assert len(pts) == len(df)
    assert P_COLUMN in pts.columns
    assert pts[P_COLUMN].dtype == np.uint16
    assert md.axes == ("x", "y", "z") and md.levels[0].grid_shape[2] == 1  # all axes, a single tile along z
    attrs = zarr.open_group(path / "points" / "transcripts").attrs.asdict()
    assert attrs["spatialdata_attrs"]["version"] == {"parquet": "0.3", "zarr": "0.3-experimental"}[storage]
    assert "spatial_index" in attrs
    # the same layout in both formats; Parquet adds the sidecar
    element = path / "points" / "transcripts"
    assert (element / "spatial" / "tile_offsets").exists() and (element / "feature" / "feature_offsets").exists()
    assert "p_bits" not in attrs["spatial_index"] and attrs["spatial_index"]["feature_key"] == "gene"
    assert (element / "spatial_index.parquet.json").exists() == (storage == "parquet")
    assert ("parquet" in attrs["spatial_index"]) == (storage == "parquet")
    # offsets: the smallest integer type
    assert zarr.open_array(element / "spatial" / "tile_offsets" / "0").dtype == np.int32

    # tile-major order: sorted by band (coarsest first), tile, p
    band = md.band_of_k(pts[P_COLUMN].to_numpy())
    assert np.all(np.diff(-band) >= 0)

    # feature-major order: sorted by feature, then p; F and E(l) delimit the features and their levels
    fdf = index.table("gene").read_ranges(np.array([0]), np.array([len(df)]), ["gene", P_COLUMN])
    fdf = fdf.to_pandas() if hasattr(fdf, "to_pandas") else fdf
    cats = index.categories("gene")
    codes = pd.Categorical(fdf["gene"].astype(str), categories=cats).codes.astype(np.int64)
    k = fdf[P_COLUMN].to_numpy().astype(np.int64)
    assert np.all(np.diff(codes) >= 0)
    same = np.diff(codes) == 0
    assert np.all(np.diff(k)[same] >= 0)
    F = zarr.open_array(element / "feature" / "feature_offsets" / "0")[:]
    assert len(F) == len(cats) + 1 and F[-1] == len(df)
    np.testing.assert_array_equal(F[:-1], np.searchsorted(codes, np.arange(len(cats))))
    for level in range(1, md.n_levels):
        E = zarr.open_array(element / "feature" / "feature_offsets" / str(level))[:]
        assert len(E) == len(cats)
        expected_E = [F[g] + int(np.sum(k[F[g] : F[g + 1]] < md.levels[level].P * 2**16)) for g in range(len(cats))]
        np.testing.assert_array_equal(E, expected_E)

    # all points at level 0
    full = index.query()
    assert len(full) == len(df)

    lo, hi = np.array([250.0, 150.0]), np.array([420.0, 260.0])
    in_box = (df.x >= lo[0]) & (df.x <= hi[0]) & (df.y >= lo[1]) & (df.y <= hi[1])
    q = index.query(lo, hi)
    assert len(q) == int(in_box.sum())

    # levels are nested and follow P
    pts_box = pts[(pts.x >= lo[0]) & (pts.x <= hi[0]) & (pts.y >= lo[1]) & (pts.y <= hi[1])]
    for level in range(md.n_levels):
        ql = index.query(lo, hi, level=level)
        expected = int((pts_box[P_COLUMN] < md.levels[level].P * 2**16).sum())
        assert len(ql) == expected

    # budget
    qb = index.query(lo, hi, budget=0.1)
    assert len(qb) == int((pts_box[P_COLUMN] < 0.1 * 2**16).sum())

    # feature-major and tile-major give the same points
    genes = ["g0", "g7", "g29"]
    for level in (0, md.L):
        a = index.query(lo, hi, level=level, features=genes, use_feature_index=True)
        b = index.query(lo, hi, level=level, features=genes, use_feature_index=False)
        key = ["x", "y", "gene", P_COLUMN]
        a = a[key].sort_values(key).reset_index(drop=True)
        b = b[key].sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_categorical=False)
        expected = int(((pts_box[P_COLUMN] < md.levels[level].P * 2**16) & pts_box.gene.isin(genes)).sum())
        assert len(a) == expected
    # whole-dataset feature query (no box): the feature-major table reads fewer rows
    a = index.query(features=["g3"])
    assert len(a) == int((df.gene == "g3").sum())
    assert index.last_used_feature_index

    # budget without reading p: about the same number of points
    qa = index.query(lo, hi, budget=0.1, exact_budget=False)
    assert abs(len(qa) - len(qb)) <= 0.2 * len(qb) + 20
    qa = index.query(features=["g0"], budget=0.1, exact_budget=False)
    n_g0 = int((df.gene == "g0").sum())
    assert abs(len(qa) - 0.1 * n_g0) <= 0.2 * 0.1 * n_g0 + 20


def test_rebuild_keeps_p(sdata_path):
    path, _ = sdata_path
    sdata = read_zarr(path)
    build_points_spatial_index(sdata, "transcripts", target_points_per_tile=500)
    p1 = np.sort(read_zarr(path)["transcripts"][P_COLUMN].compute().to_numpy())
    sdata = read_zarr(path)
    build_points_spatial_index(sdata, "transcripts", tile_size=37.0, storage="zarr")
    p2 = np.sort(read_zarr(path)["transcripts"][P_COLUMN].compute().to_numpy())
    np.testing.assert_array_equal(p1, p2)
    index = read_points_spatial_index(path / "points" / "transcripts")
    assert index.metadata.levels[0].tile_size[:2] == (37.0, 37.0)


def test_band_boundaries():
    # p = P(l) exactly is NOT in level l (level l holds p < P(l))
    lv0 = LevelGrid((0.0, 0.0), (1.0, 1.0), (4, 4), 1.0)
    md = SpatialIndexMetadata(axes=("x", "y"), levels=tuple(merge_rule(lv0)))
    t = md.thresholds()  # 65536, 16384, 4096
    k = np.array([0, 4095, 4096, 16383, 16384, 65535])
    np.testing.assert_array_equal(md.band_of_k(k), [2, 2, 1, 1, 0, 0])
    np.testing.assert_array_equal(md.band_of(k / 2**16), [2, 2, 1, 1, 0, 0])
    assert t[1] == 16384


def test_metadata_version_suffix():
    lv0 = LevelGrid((0.0, 0.0), (1.0, 1.0), (4, 4), 1.0)
    for v in ("0.1.0-draft", "0.1.0-draft+csv", "0.2.0+parquet"):
        with pytest.raises(ValueError, match="version"):
            SpatialIndexMetadata(axes=("x", "y"), levels=(lv0,), version=v).validate()
    md = SpatialIndexMetadata(axes=("x", "y"), levels=(lv0,), version="0.1.0-draft+zarr")
    md.validate()
    assert md.storage == "zarr"
    assert SpatialIndexMetadata.from_dict(md.to_dict()) == md
    # non-nested grids are allowed (RFC 3 no longer requires that the grids refine each other)
    lv1 = LevelGrid((0.5, 0.0), (3.0, 3.0), (2, 2), 0.25)
    SpatialIndexMetadata(axes=("x", "y"), levels=(lv0, lv1)).validate()
