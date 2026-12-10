"""Dask scaling guards: lazy paths must match eager results exactly.

Each test compares a chunked (irregular chunks) lazy computation against
the eager NumPy/pandas reference and asserts identical plotted/reduced
values. Sizes are kept small (<1M elements); benchmarks/bench_dask_scaling.py
covers representative large-array timing/memory.
"""

import matplotlib

matplotlib.use("Agg")

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from monet_plots.plot_utils import coarsen_for_display, is_lazy
from monet_plots.plots.rank_histogram import RankHistogramPlot
from monet_plots.plots.windrose import Windrose
from monet_plots.verification_metrics import (
    compute_binned_quantiles,
    compute_radar_metrics,
)


def _bars_and_expected(plot):
    bars = [tuple(float(v) for v in c.datavalues) for c in plot.ax.containers]
    expected = [float(ln.get_ydata()[0]) for ln in plot.ax.lines]
    return bars, expected


def test_rank_histogram_lazy_matches_eager_plain_and_counts():
    rng = np.random.default_rng(0)
    ranks = rng.integers(0, 21, 200_000).astype(float)
    ranks[::10007] = np.nan
    ranks[5] = 25  # out of range for n_members=20
    ranks[6] = 1.5  # non-integer rank
    data = xr.DataArray(ranks.reshape(400, 500), dims=("t", "x"), name="rank")

    for normalize in (True, False):
        eager = RankHistogramPlot()
        eager.plot(data, rank_col="rank", n_members=20, normalize=normalize)
        lazy = RankHistogramPlot()
        lazy.plot(
            data.chunk({"t": 7, "x": 13}),
            rank_col="rank",
            n_members=20,
            normalize=normalize,
        )
        assert _bars_and_expected(lazy) == _bars_and_expected(eager)


def test_rank_histogram_lazy_matches_eager_grouped():
    rng = np.random.default_rng(1)
    ranks = rng.integers(0, 11, 200_000).astype(float)
    labels = rng.integers(0, 3, 200_000).astype(float)
    labels[::99991] = np.nan
    ds = xr.Dataset(
        {
            "rank": (("t", "x"), ranks.reshape(400, 500)),
            "lead": (("t", "x"), labels.reshape(400, 500)),
        }
    )
    eager = RankHistogramPlot()
    eager.plot(ds, rank_col="rank", n_members=10, label_col="lead")
    lazy = RankHistogramPlot()
    lazy.plot(
        ds.chunk({"t": 17, "x": 53}),
        rank_col="rank",
        n_members=10,
        label_col="lead",
    )
    assert _bars_and_expected(lazy) == _bars_and_expected(eager)


def test_radar_metrics_lazy_matches_eager():
    rng = np.random.default_rng(7)
    obs = rng.random(200_000) * 10
    mod = obs + rng.random(200_000)
    obs[::997] = np.nan
    mod[::613] = np.inf
    expected = compute_radar_metrics(obs, mod)
    lazy = compute_radar_metrics(
        xr.DataArray(da.from_array(obs, chunks=10_000)),
        xr.DataArray(da.from_array(mod, chunks=7_777)),
    )
    for var in expected.data_vars:
        assert float(lazy[var]) == pytest.approx(float(expected[var]), abs=1e-8)


def test_binned_quantiles_chunked_matches_eager():
    rng = np.random.default_rng(3)
    shape = (20, 4000)
    values = xr.DataArray(rng.random(shape) * 300, dims=("t", "x"))
    heights = xr.DataArray(rng.random(shape) * 1000, dims=("t", "x"))
    heights.values[::997] = np.nan
    expected = compute_binned_quantiles(values, heights, bins=10).compute()
    lazy = compute_binned_quantiles(
        values.chunk({"t": 4, "x": 999}), heights.chunk({"t": 4, "x": 999}), bins=10
    )
    for var in expected.data_vars:
        np.testing.assert_allclose(
            lazy[var].values, expected[var].values, equal_nan=True
        )


def test_windrose_lazy_histogram_matches_eager():
    rng = np.random.default_rng(5)
    shape = (101, 100)
    wd = xr.DataArray(rng.random(shape) * 360, dims=("y", "x"))
    ws = xr.DataArray(rng.random(shape) * 30, dims=("y", "x"))
    eager = Windrose(wd=wd, ws=ws)
    lazy = Windrose(
        wd=wd.chunk({"y": 7, "x": 13}), ws=ws.chunk({"y": 29, "x": 3})
    )
    for percentage in (False, True):
        h_eager, dir_e, speed_e = eager._compute_windrose_histogram(
            bins=8, rose_bins=4, percentage=percentage
        )
        h_lazy, dir_l, speed_l = lazy._compute_windrose_histogram(
            bins=8, rose_bins=4, percentage=percentage
        )
        np.testing.assert_array_equal(h_lazy, h_eager)
        np.testing.assert_array_equal(dir_l, dir_e)
        np.testing.assert_array_equal(speed_l, speed_e)


def test_coarsen_for_display_caps_dims_and_stays_lazy():
    field = xr.DataArray(
        da.random.default_rng(0).random((2100, 100), chunks=(128, 100)),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(0, 21, 2100), "lon": np.linspace(0, 1, 100)},
    )
    display = coarsen_for_display(field)
    assert display.sizes["lat"] <= 2048
    assert is_lazy(display)
    small = field.isel(lat=slice(0, 10))
    assert coarsen_for_display(small) is small


def test_kde_sample_cap_identity_and_stride(monkeypatch):
    from monet_plots.plots import kde as kde_mod

    values = np.linspace(0, 1, 100_000)
    capped, _ = kde_mod._limit_sample(values)
    assert capped is values

    monkeypatch.setattr(kde_mod, "_KDE_MAX_SAMPLES", 1_000)
    weights = np.ones(100_000)
    capped, capped_w = kde_mod._limit_sample(values, weights)
    assert len(capped) == 1_000
    np.testing.assert_array_equal(capped, values[::100])
    np.testing.assert_array_equal(capped_w, weights[::100])
