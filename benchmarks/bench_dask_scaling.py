"""Baseline/after benchmark for Dask scaling of monet-plots entry points.

Usage (isolate peak RSS per case in a subprocess):
    .venv/bin/python benchmarks/bench_dask_scaling.py --case rankhist
    for c in metrics rankhist reliability windrose binned_quantiles radar spatial_imshow; do
        .venv/bin/python benchmarks/bench_dask_scaling.py --case $c
    done

Each case builds chunked (lazy) inputs, then times the public call plus
figure export (or result compute for metrics), and prints one JSON line:
{case, call_s, export_s, lazy_result, peak_rss_mb, elements}.
"""

import argparse
import io
import json
import resource
import time

import matplotlib

matplotlib.use("Agg")


def peak_rss_mb() -> float:
    # macOS: ru_maxrss is bytes; Linux: KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e6 if rss > 1e7 else rss / 1e3


def savefig(fig) -> float:
    start = time.perf_counter()
    fig.savefig(io.BytesIO(), format="png")
    return time.perf_counter() - start


def case_metrics() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots import verification_metrics as vm
    from monet_plots.plot_utils import is_lazy

    rng = da.random.default_rng(0)
    shape = (100, 250, 1000)  # 25M elements per array
    chunks = (10, 50, 200)
    obs = xr.DataArray(rng.random(shape, chunks=chunks), dims=("t", "y", "x"))
    mod = obs + 0.1 * rng.random(shape, chunks=chunks)

    out = {}
    for name, func in [
        ("bias", vm.compute_bias),
        ("rmse", vm.compute_rmse),
        ("mae", vm.compute_mae),
        ("corr", vm.compute_corr),
        ("nmb", vm.compute_nmb),
    ]:
        start = time.perf_counter()
        res = func(obs, mod)
        call_s = time.perf_counter() - start
        lazy = bool(is_lazy(res))
        export_s = 0.0
        if lazy:
            start = time.perf_counter()
            res.compute()
            export_s = time.perf_counter() - start
        out[name] = {
            "call_s": round(call_s, 3),
            "lazy": lazy,
            "compute_s": round(export_s, 3),
        }
    return {"metrics": out, "elements": int(obs.size)}


def case_rankhist() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots.plots.rank_histogram import RankHistogramPlot

    rng = da.random.default_rng(1)
    ranks = (rng.random((100, 200, 1000), chunks=(10, 100, 1000)) * 21).astype("int64")
    data = xr.DataArray(ranks, dims=("t", "y", "x"), name="rank")
    plot = RankHistogramPlot()
    start = time.perf_counter()
    plot.plot(data, rank_col="rank", n_members=20)
    call_s = time.perf_counter() - start
    return {
        "call_s": round(call_s, 3),
        "export_s": round(savefig(plot.fig), 3),
        "elements": int(data.size),
    }


def case_reliability() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots.plots.reliability_diagram import ReliabilityDiagramPlot

    rng = da.random.default_rng(2)
    shape, chunks = (100, 200, 1000), (10, 100, 1000)  # 20M
    prob = rng.random(shape, chunks=chunks)
    obs = (rng.random(shape, chunks=chunks) < prob).astype("float32")
    ds = xr.Dataset({"prob": (("t", "y", "x"), prob), "obs": (("t", "y", "x"), obs)})
    plot = ReliabilityDiagramPlot()
    start = time.perf_counter()
    plot.plot(ds, forecasts_col="prob", observations_col="obs")
    call_s = time.perf_counter() - start
    return {
        "call_s": round(call_s, 3),
        "export_s": round(savefig(plot.fig), 3),
        "elements": int(ds["prob"].size),
    }


def case_windrose() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots.plots.windrose import Windrose

    rng = da.random.default_rng(3)
    shape, chunks = (200, 100, 1000), (20, 100, 1000)  # 20M
    wd = xr.DataArray(rng.random(shape, chunks=chunks) * 360, dims=("t", "y", "x"))
    ws = xr.DataArray(rng.random(shape, chunks=chunks) * 30, dims=("t", "y", "x"))
    plot = Windrose(wd=wd, ws=ws)
    start = time.perf_counter()
    plot.plot()
    call_s = time.perf_counter() - start
    return {
        "call_s": round(call_s, 3),
        "export_s": round(savefig(plot.fig), 3),
        "elements": int(ws.size),
    }


def case_binned_quantiles() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots.plot_utils import is_lazy
    from monet_plots.verification_metrics import compute_binned_quantiles

    rng = da.random.default_rng(4)
    shape, chunks = (100, 100, 1000), (10, 100, 1000)  # 10M
    data = xr.DataArray(rng.random(shape, chunks=chunks) * 300, dims=("t", "y", "x"))
    bin_data = xr.DataArray(
        rng.random(shape, chunks=chunks) * 1000, dims=("t", "y", "x")
    )
    start = time.perf_counter()
    res = compute_binned_quantiles(data, bin_data, bins=10)
    call_s = time.perf_counter() - start
    start = time.perf_counter()
    res.compute()
    return {
        "call_s": round(call_s, 3),
        "lazy_result": bool(is_lazy(res)),
        "compute_s": round(time.perf_counter() - start, 3),
        "elements": int(data.size),
    }


def case_radar() -> dict:
    import dask.array as da
    import xarray as xr

    from monet_plots.plot_utils import is_lazy
    from monet_plots.verification_metrics import compute_radar_metrics

    rng = da.random.default_rng(5)
    shape, chunks = (100, 100, 1000), (10, 100, 1000)  # 10M
    obs = xr.DataArray(rng.random(shape, chunks=chunks) * 10, dims=("t", "y", "x"))
    mod = obs + rng.random(shape, chunks=chunks)
    start = time.perf_counter()
    res = compute_radar_metrics(obs, mod)
    call_s = time.perf_counter() - start
    lazy = bool(is_lazy(res))
    export_s = 0.0
    if lazy:
        start = time.perf_counter()
        res.compute()
        export_s = time.perf_counter() - start
    return {
        "call_s": round(call_s, 3),
        "lazy_result": lazy,
        "compute_s": round(export_s, 3),
        "elements": int(obs.size),
    }


def case_spatial_imshow() -> dict:
    import dask.array as da
    import numpy as np
    import xarray as xr

    from monet_plots.plots.spatial_imshow import SpatialImshowPlot

    rng = da.random.default_rng(6)
    ny, nx = 2000, 4000  # 8M pixels
    field = xr.DataArray(
        rng.random((ny, nx), chunks=(256, 256)).astype("float32"),
        dims=("lat", "lon"),
        coords={"lat": np.linspace(25, 50, ny), "lon": np.linspace(-120, -70, nx)},
        name="test_var",
    )
    plot = SpatialImshowPlot(field, None)
    start = time.perf_counter()
    plot.plot(coastlines=False)
    call_s = time.perf_counter() - start
    return {
        "call_s": round(call_s, 3),
        "export_s": round(savefig(plot.fig), 3),
        "elements": int(field.size),
    }


CASES = {
    "metrics": case_metrics,
    "rankhist": case_rankhist,
    "reliability": case_reliability,
    "windrose": case_windrose,
    "binned_quantiles": case_binned_quantiles,
    "radar": case_radar,
    "spatial_imshow": case_spatial_imshow,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    args = parser.parse_args()
    result = CASES[args.case]()
    result["case"] = args.case
    result["peak_rss_mb"] = round(peak_rss_mb(), 1)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
