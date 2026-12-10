from typing import Any, Dict, List, Optional, Tuple, Union

import monet_stats
import numpy as np
import xarray as xr
from monet_stats import *  # noqa: F401, F403 – re-export all public statistics

try:
    import dask.array as da
except ImportError:  # pragma: no cover
    da = None


def _update_history(obj: Any, msg: str) -> Any:
    """Updates the history attribute of an xarray object.

    Parameters
    ----------
    obj : Any
        The object to update (typically xarray.DataArray or xarray.Dataset).
    msg : str
        The message to add to the history.

    Returns
    -------
    Any
        The object with the updated history.
    """
    if isinstance(obj, (xr.DataArray, xr.Dataset)):
        history = obj.attrs.get("history", "")
        obj.attrs["history"] = f"{msg} (monet-plots); {history}"
    return obj


def compute_pod(
    hits: Union[int, np.ndarray, xr.DataArray],
    misses: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Probability of Detection (POD) or Hit Rate.

    POD = Hits / (Hits + Misses)

    Parameters
    ----------
    hits : Union[int, np.ndarray, xr.DataArray]
        Number of hits.
    misses : Union[int, np.ndarray, xr.DataArray]
        Number of misses.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated POD.
    """
    denominator = hits + misses
    if isinstance(hits, (xr.DataArray, xr.Dataset)):
        # Avoid divide-by-zero warnings with lazy backends by only dividing by a safe denominator.
        safe_denominator = xr.where(denominator != 0, denominator, 1)
        res = xr.where(denominator != 0, hits / safe_denominator, 0)
        return _update_history(res, "Calculated POD")

    return np.divide(
        hits,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_far(
    hits: Union[int, np.ndarray, xr.DataArray],
    fa: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates False Alarm Ratio (FAR).

    FAR = False Alarms / (Hits + False Alarms)

    Parameters
    ----------
    hits : Union[int, np.ndarray, xr.DataArray]
        Number of hits.
    fa : Union[int, np.ndarray, xr.DataArray]
        Number of false alarms.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated FAR.
    """
    denominator = hits + fa
    if isinstance(hits, (xr.DataArray, xr.Dataset)):
        res = fa / denominator
        res = res.where(denominator != 0, 0)
        return _update_history(res, "Calculated FAR")

    return np.divide(
        fa,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_success_ratio(
    hits: Union[int, np.ndarray, xr.DataArray],
    fa: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Success Ratio (SR).

    SR = 1 - FAR = Hits / (Hits + False Alarms)

    Parameters
    ----------
    hits : Union[int, np.ndarray, xr.DataArray]
        Number of hits.
    fa : Union[int, np.ndarray, xr.DataArray]
        Number of false alarms.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated Success Ratio.
    """
    denominator = hits + fa
    if isinstance(hits, (xr.DataArray, xr.Dataset)):
        res = hits / denominator
        res = res.where(denominator != 0, 0)
        return _update_history(res, "Calculated Success Ratio")

    return np.divide(
        hits,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_csi(
    hits: Union[int, np.ndarray, xr.DataArray],
    misses: Union[int, np.ndarray, xr.DataArray],
    fa: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Critical Success Index (CSI).

    CSI = Hits / (Hits + Misses + False Alarms)

    Parameters
    ----------
    hits : Union[int, np.ndarray, xr.DataArray]
        Number of hits.
    misses : Union[int, np.ndarray, xr.DataArray]
        Number of misses.
    fa : Union[int, np.ndarray, xr.DataArray]
        Number of false alarms.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated CSI.
    """
    denominator = hits + misses + fa
    if isinstance(hits, (xr.DataArray, xr.Dataset)):
        res = hits / denominator
        res = res.where(denominator != 0, 0)
        return _update_history(res, "Calculated CSI")

    return np.divide(
        hits,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_frequency_bias(
    hits: Union[int, np.ndarray, xr.DataArray],
    misses: Union[int, np.ndarray, xr.DataArray],
    fa: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Frequency Bias.

    Bias = (Hits + False Alarms) / (Hits + Misses)

    Parameters
    ----------
    hits : Union[int, np.ndarray, xr.DataArray]
        Number of hits.
    misses : Union[int, np.ndarray, xr.DataArray]
        Number of misses.
    fa : Union[int, np.ndarray, xr.DataArray]
        Number of false alarms.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated Frequency Bias.
    """
    numerator = hits + fa
    denominator = hits + misses
    if isinstance(hits, (xr.DataArray, xr.Dataset)):
        res = numerator / denominator
        res = res.where(denominator != 0, 0)
        return _update_history(res, "Calculated Frequency Bias")

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_pofd(
    fa: Union[int, np.ndarray, xr.DataArray],
    cn: Union[int, np.ndarray, xr.DataArray],
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Probability of False Detection (POFD).

    POFD = False Alarms / (False Alarms + Correct Negatives)

    Parameters
    ----------
    fa : Union[int, np.ndarray, xr.DataArray]
        Number of false alarms.
    cn : Union[int, np.ndarray, xr.DataArray]
        Number of correct negatives.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated POFD.
    """
    denominator = fa + cn
    if isinstance(fa, (xr.DataArray, xr.Dataset)):
        res = fa / denominator
        res = res.where(denominator != 0, 0)
        return _update_history(res, "Calculated POFD")

    return np.divide(
        fa,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_bias(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Mean Bias using monet-stats.

    Bias = Mean(mod - obs)

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the mean.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated Mean Bias.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1.0, 2.0, 3.0])
    >>> mod = np.array([1.1, 2.1, 3.1])
    >>> compute_bias(obs, mod)
    0.1
    """
    # monet_stats.MB(a, b) computes mean(b - a); pass (obs, mod) to get mean(mod - obs)
    res = monet_stats.MB(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated Mean Bias along {dim}")
    return res


def compute_binned_quantiles(
    data: Union[np.ndarray, xr.DataArray],
    bin_data: Union[np.ndarray, xr.DataArray],
    bins: Any = 10,
    quantiles: Union[float, list[float], tuple[float, ...]] = (0.25, 0.5, 0.75),
    dim: Optional[Union[str, list[str]]] = None,
) -> xr.Dataset:
    """
    Calculates quantiles of data binned by another variable (e.g., altitude).

    Supports lazy evaluation for Dask-backed Xarray objects. Bins include their
    right edge, and the first bin also includes its left edge. Empty bins
    return NaN quantiles.

    Parameters
    ----------
    data : Union[np.ndarray, xr.DataArray]
        The data to calculate quantiles for.
    bin_data : Union[np.ndarray, xr.DataArray]
        The data to use for binning (e.g., altitude).
    bins : Any, optional
        Number of bins or bin edges, by default 10.
    quantiles : Union[float, list[float]], optional
        The quantiles to calculate, by default [0.25, 0.5, 0.75].
    dim : str or list of str, optional
        The dimension(s) to reduce. If None, all dimensions are reduced.

    Returns
    -------
    xr.Dataset
        Dataset containing binned quantiles.
    """
    if not isinstance(data, xr.DataArray):
        data = xr.DataArray(data)
    if not isinstance(bin_data, xr.DataArray):
        bin_data = xr.DataArray(bin_data)

    levels = np.atleast_1d(quantiles).astype(float)
    if isinstance(bins, (int, np.integer)):
        if bins < 1:
            raise ValueError("bins must be a positive integer")
        finite_bins = bin_data.where(np.isfinite(bin_data))
        limits = xr.Dataset(
            {"lower": finite_bins.min(), "upper": finite_bins.max()}
        ).compute()
        bounds = [limits["lower"].item(), limits["upper"].item()]
        if not np.isfinite(bounds).all():
            raise ValueError("Automatic bins require finite binning values")
        edges = np.histogram_bin_edges(bounds, bins=bins)
    else:
        edges = np.asarray(bins, dtype=float)
        if (
            edges.ndim != 1
            or edges.size < 2
            or np.isnan(edges).any()
            or not (edges[1:] > edges[:-1]).all()
        ):
            raise ValueError("Bin edges must be strictly increasing")

    midpoints = (edges[:-1] + edges[1:]) / 2
    dask_backed = da is not None and (
        isinstance(getattr(data, "data", None), da.Array)
        or isinstance(getattr(bin_data, "data", None), da.Array)
    )
    per_bin = []
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        above_left = bin_data >= left if index == 0 else bin_data > left
        mask = above_left & (bin_data <= right) & np.isfinite(bin_data)
        binned_bin = data.where(mask).quantile(levels, dim=dim, skipna=True)
        if dask_backed:
            # Bounded-memory path: compute one bin at a time. The combined
            # lazy graph keeps every bin's masked copy alive at once
            # (multi-GB peaks at 10M elements); sequential computes hold
            # one bin's intermediates and produce identical values. The
            # result is tiny (bins x quantiles), so eager materialization
            # at this boundary does not sacrifice pipeline memory.
            binned_bin = binned_bin.compute()
        per_bin.append(binned_bin)

    binned = xr.concat(per_bin, dim=xr.IndexVariable("bin_center", midpoints))
    res = xr.Dataset(
        {
            f"q{level}": binned.isel(quantile=index, drop=True)
            for index, level in enumerate(levels)
        }
    )
    res = _update_history(res, "Calculated binned quantiles")
    if dask_backed:
        # Re-wrap the tiny result as dask-backed so the lazy-in/lazy-out
        # contract (``.chunks``, composable ``.compute()``) is preserved
        # even though bins were computed sequentially above.
        res = res.chunk({})
    return res


def compute_binned_bias(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    n_bins: int = 10,
    bin_range: Optional[tuple[float, float]] = None,
    dim: Optional[Union[str, list[str]]] = None,
) -> xr.Dataset:
    """
    Calculates mean bias binned by observed values.

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    n_bins : int, optional
        Number of bins for observed values, by default 10.
    bin_range : tuple[float, float], optional
        The (min, max) range for the bins. If not provided and data is lazy,
        min/max will be computed from the data (triggering a compute).
        Providing `bin_range` ensures full laziness for Dask-backed inputs.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the statistics.
        If None, all dimensions are used.

    Returns
    -------
    xr.Dataset
        Dataset containing 'bias_mean', 'bias_std', and 'count' binned by obs.
        The bins are represented by their centers in the 'bin_center' coordinate.
    """
    if not isinstance(obs, xr.DataArray):
        obs = xr.DataArray(obs)
    if not isinstance(mod, xr.DataArray):
        mod = xr.DataArray(mod)

    bias = mod - obs
    bias.name = "bias"

    # Determine bins. For dask-backed arrays, xarray requires explicit bin edges.
    # We also explicitly compute them for eager arrays to ensure parity.
    midpoints = None
    if isinstance(n_bins, int):
        if bin_range is not None:
            obs_min, obs_max = bin_range
        else:
            if hasattr(obs.data, "chunks"):
                import dask

                # We must compute min/max to establish the bin edges for the Dask graph.
                # Documented compute for lazy data when no bin_range is provided.
                obs_min, obs_max = dask.compute(obs.min(), obs.max())
            else:
                obs_min, obs_max = obs.min(), obs.max()

        bins = np.linspace(float(obs_min), float(obs_max), n_bins + 1)
        midpoints = (bins[:-1] + bins[1:]) / 2
    else:
        bins = n_bins
        if isinstance(bins, (np.ndarray, list)):
            bins_arr = np.asarray(bins)
            midpoints = (bins_arr[:-1] + bins_arr[1:]) / 2

    # Use xarray's groupby_bins, which leverages flox if installed for lazy dask support.
    binned = bias.groupby_bins(obs, bins=bins)

    res = xr.Dataset(
        {
            "bias_mean": binned.mean(dim=dim),
            "bias_std": binned.std(dim=dim),
            "bias_count": binned.count(dim=dim),
        }
    )

    # Convert Interval index to bin centers for plotting.
    bin_coords = [c for c in res.coords if "_bins" in str(c)]
    if bin_coords:
        bin_coord = bin_coords[0]
        if midpoints is not None:
            res = res.assign_coords({bin_coord: midpoints})
        else:
            # Fallback for complex bin specifications: metadata-only compute.
            midpoints = [i.mid for i in res.coords[bin_coord].values]
            res = res.assign_coords({bin_coord: midpoints})
        res = res.rename({bin_coord: "bin_center"})

    return _update_history(res, "Calculated binned bias")


def compute_rmse(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Root Mean Square Error (RMSE) using monet-stats.

    RMSE = sqrt(Mean((mod - obs)**2))

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the mean.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated RMSE.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1.0, 2.0])
    >>> mod = np.array([1.1, 2.2])
    >>> compute_rmse(obs, mod)
    0.158113883008419
    """
    res = monet_stats.RMSE(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated RMSE along {dim}")
    return res


def compute_mae(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Mean Absolute Error (MAE) using monet-stats.

    MAE = Mean(abs(mod - obs))

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the mean.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated MAE.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1.0, 2.0])
    >>> mod = np.array([1.1, 1.9])
    >>> compute_mae(obs, mod)
    0.1
    """
    res = monet_stats.MAE(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated MAE along {dim}")
    return res


def compute_mfb(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Mean Fractional Bias (MFB) using monet-stats.

    MFB = Mean(200 * (mod - obs) / (mod + obs))

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the mean.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated MFB.
    """
    # For element-wise (dim=[]), monet_stats.FB uses axis=None which reduces.
    # We need to handle dim=[] explicitly if monet-stats doesn't support it for per-element.
    if dim == [] or dim == ():
        num = 200.0 * (mod - obs)
        den = mod + obs
        if isinstance(num, (xr.DataArray, xr.Dataset)):
            return (num / den).where(den != 0, np.nan)
        return np.divide(
            num, den, out=np.full(num.shape, np.nan, dtype=float), where=den != 0
        )

    res = monet_stats.FB(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated MFB along {dim}")
    return res


def compute_mfe(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Mean Fractional Error (MFE) using monet-stats.

    MFE = Mean(200 * abs(mod - obs) / (mod + obs))

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the mean.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated MFE.
    """
    if dim == [] or dim == ():
        num = 200.0 * np.abs(mod - obs)
        den = mod + obs
        if isinstance(num, (xr.DataArray, xr.Dataset)):
            return (num / den).where(den != 0, np.nan)
        return np.divide(
            num, den, out=np.full(num.shape, np.nan, dtype=float), where=den != 0
        )

    res = monet_stats.FE(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated MFE along {dim}")
    return res


def compute_nmb(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Normalized Mean Bias (NMB) using monet-stats.

    NMB = 100 * Sum(mod - obs) / Sum(obs)

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the sum.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated NMB.
    """
    if dim == [] or dim == ():
        num = 100.0 * (mod - obs)
        den = obs
        if isinstance(num, (xr.DataArray, xr.Dataset)):
            return (num / den).where(den != 0, np.nan)
        return np.divide(
            num, den, out=np.full(num.shape, np.nan, dtype=float), where=den != 0
        )

    res = monet_stats.NMB(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated NMB along {dim}")
    return res


def compute_nme(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[Union[str, list[str]]] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Normalized Mean Error (NME).

    NME = 100 * Sum(abs(mod - obs)) / Sum(obs)

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str or list of str, optional
        The dimension(s) over which to calculate the sum.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated NME.
    """
    diff_abs = np.abs(mod - obs)
    if isinstance(diff_abs, (xr.DataArray, xr.Dataset)):
        num = diff_abs.sum(dim=dim)
        den = obs.sum(dim=dim)
        res = (100.0 * num / den).where(den != 0, np.nan)
        return _update_history(res, f"Calculated NME along {dim}")
    # Fallback for numpy/pandas
    if dim == [] or dim == ():
        num = diff_abs
        den = obs
    else:
        num = np.sum(diff_abs, axis=dim)
        den = np.sum(obs, axis=dim)
    return 100.0 * np.divide(
        num, den, out=np.full(np.shape(num), np.nan, dtype=float), where=den != 0
    )


def compute_corr(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    dim: Optional[str] = None,
) -> Union[float, np.ndarray, xr.DataArray]:
    """
    Calculates Pearson correlation coefficient using monet-stats.

    Parameters
    ----------
    obs : Union[np.ndarray, xr.DataArray]
        Observed values.
    mod : Union[np.ndarray, xr.DataArray]
        Model values.
    dim : str, optional
        The dimension over which to calculate the correlation.

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated correlation.

    Examples
    --------
    >>> import numpy as np
    >>> obs = np.array([1, 2, 3])
    >>> mod = np.array([2, 4, 6])
    >>> compute_corr(obs, mod)
    1.0
    """
    res = monet_stats.correlation(obs, mod, axis=dim)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated correlation along {dim}")
    return res


def compute_auc(
    x: Union[np.ndarray, xr.DataArray],
    y: Union[np.ndarray, xr.DataArray],
    dim: Optional[str] = None,
) -> Union[float, xr.DataArray]:
    """
    Calculates Area Under Curve (AUC) using the trapezoidal rule.

    Supports lazy evaluation via Dask and multidimensional xarray objects.

    Parameters
    ----------
    x : Union[np.ndarray, xr.DataArray]
        x-coordinates (e.g., POFD).
    y : Union[np.ndarray, xr.DataArray]
        y-coordinates (e.g., POD).
    dim : str, optional
        The dimension along which to integrate. Required if x, y are
        multidimensional xarray objects. If not provided and inputs are
        1D xarray objects, the only dimension is used.

    Returns
    -------
    Union[float, xr.DataArray]
        The calculated AUC. Returns xarray.DataArray if inputs are xarray.
    """
    if isinstance(x, xr.DataArray) and isinstance(y, xr.DataArray):
        if dim is None:
            if x.ndim == 1:
                dim = x.dims[0]
            else:
                raise ValueError(
                    "dim must be provided for multidimensional xarray inputs"
                )

        # Ensure the integration dimension is not chunked for the ufunc
        x = x.chunk({dim: -1})
        y = y.chunk({dim: -1})

        def _auc_ufunc(x_arr, y_arr):
            # x_arr and y_arr have the core dimension as the last axis
            sort_idx = np.argsort(x_arr, axis=-1)
            x_sorted = np.take_along_axis(x_arr, sort_idx, axis=-1)
            y_sorted = np.take_along_axis(y_arr, sort_idx, axis=-1)
            return np.trapezoid(y_sorted, x_sorted, axis=-1)

        res = xr.apply_ufunc(
            _auc_ufunc,
            x,
            y,
            input_core_dims=[[dim], [dim]],
            dask="parallelized",
            output_dtypes=[float],
        )
        return _update_history(res, f"Calculated AUC along dimension {dim}")

    # Fallback for numpy or mixed
    x_val = np.asarray(x)
    y_val = np.asarray(y)

    # Ensure sorted by x
    sort_idx = np.argsort(x_val)
    auc = np.trapezoid(y_val[sort_idx], x_val[sort_idx])

    if isinstance(x, (xr.DataArray, xr.Dataset)) or isinstance(
        y, (xr.DataArray, xr.Dataset)
    ):
        res = xr.DataArray(auc, name="auc")
        return _update_history(res, "Calculated AUC")

    return float(auc)


def compute_reliability_curve(
    forecasts: Union[np.ndarray, xr.DataArray],
    observations: Union[np.ndarray, xr.DataArray],
    n_bins: int = 10,
) -> Tuple[
    Union[np.ndarray, xr.DataArray],
    Union[np.ndarray, xr.DataArray],
    Union[np.ndarray, xr.DataArray],
]:
    """Computes reliability curve statistics via monet-stats.

    Parameters
    ----------
    forecasts : Any
        Array-like of forecast probabilities [0, 1].
    observations : Any
        Array-like of binary outcomes (0 or 1).
    n_bins : int, optional
        Number of bins, by default 10.

    Returns
    -------
    Tuple[Any, Any, Any]
        Tuple of (bin_centers, observed_frequencies, bin_counts).
    """
    result = monet_stats.reliability_diagram(observations, forecasts, n_bins=n_bins)
    bin_centers = result["forecast_prob"]
    observed_frequencies = result["observed_freq"]
    bin_counts = result["bin_counts"]

    is_dask_input = da is not None and (
        isinstance(forecasts, da.Array) or isinstance(observations, da.Array)
    )
    is_lazy_xarray = (
        isinstance(forecasts, xr.DataArray) and forecasts.chunks is not None
    )

    if is_dask_input and da is not None:
        bc_np = np.asarray(bin_centers)
        of_np = np.asarray(observed_frequencies)
        ct_np = np.asarray(bin_counts)
        bin_centers = da.from_array(bc_np, chunks=(len(bc_np),))
        observed_frequencies = da.from_array(of_np, chunks=(len(of_np),))
        bin_counts = da.from_array(ct_np, chunks=(len(ct_np),))

    if isinstance(forecasts, (xr.DataArray, xr.Dataset)):
        coords = {"bin_center": np.asarray(bin_centers)}
        of_data = np.asarray(observed_frequencies)
        ct_data = np.asarray(bin_counts)
        bc_data = np.asarray(bin_centers)

        if is_lazy_xarray and da is not None:
            of_data = da.from_array(of_data, chunks=(len(of_data),))
            ct_data = da.from_array(ct_data, chunks=(len(ct_data),))
            bc_data = da.from_array(bc_data, chunks=(len(bc_data),))

        observed_frequencies = xr.DataArray(
            of_data,
            coords=coords,
            dims=["bin_center"],
            name="observed_frequency",
        )
        bin_counts = xr.DataArray(
            ct_data, coords=coords, dims=["bin_center"], name="bin_count"
        )
        bin_centers = xr.DataArray(
            bc_data,
            coords=coords,
            dims=["bin_center"],
            name="bin_center",
        )
        _update_history(observed_frequencies, "Computed reliability curve")

    return bin_centers, observed_frequencies, bin_counts


def compute_brier_score_components(
    forecasts: Union[np.ndarray, xr.DataArray],
    observations: Union[np.ndarray, xr.DataArray],
    n_bins: int = 10,
) -> Dict[str, Union[float, xr.DataArray]]:
    """
    Decomposes Brier Score into Reliability, Resolution, and Uncertainty.

    BS = Reliability - Resolution + Uncertainty

    Parameters
    ----------
    forecasts : Any
        Array-like of forecast probabilities [0, 1].
    observations : Any
        Array-like of binary outcomes (0 or 1).
    n_bins : int, optional
        Number of bins for reliability curve, by default 10.

    Returns
    -------
    Dict[str, Any]
        Dictionary with keys 'reliability', 'resolution', 'uncertainty',
        and 'brier_score'.
    """
    # Use .size for dimensionality awareness
    if hasattr(forecasts, "size"):
        N = forecasts.size
    else:
        N = len(forecasts)

    base_rate = observations.mean()
    uncertainty = base_rate * (1.0 - base_rate)

    bin_centers, obs_freq, bin_counts = compute_reliability_curve(
        forecasts, observations, n_bins
    )

    # Filter out empty bins. Need to compute mask if it's Dask to allow indexing.
    # obs_freq is small (n_bins), so this is safe and necessary for Xarray.
    if isinstance(obs_freq, xr.DataArray):
        mask = ~np.isnan(obs_freq)
        if obs_freq.chunks is not None:
            mask = mask.compute()
    elif da is not None and isinstance(obs_freq, da.Array):
        mask = (~da.isnan(obs_freq)).compute()
    else:
        mask = ~np.isnan(obs_freq)

    bin_centers = bin_centers[mask]
    obs_freq = obs_freq[mask]
    bin_counts = bin_counts[mask]

    # Reliability: Weighted average of (forecast - observed_freq)^2
    reliability = (bin_counts * (bin_centers - obs_freq) ** 2).sum() / N

    # Resolution: Weighted average of (observed_freq - base_rate)**2
    resolution = (bin_counts * (obs_freq - base_rate) ** 2).sum() / N

    bs = reliability - resolution + uncertainty

    res = {
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "brier_score": bs,
    }

    # Update history for all components if they are Xarray
    for key, value in res.items():
        if isinstance(value, (xr.DataArray, xr.Dataset)):
            _update_history(value, f"Computed Brier Score component: {key}")

    return res


def compute_rank_histogram(
    ensemble: Union[np.ndarray, xr.DataArray],
    observations: Union[np.ndarray, xr.DataArray],
    member_dim: str = "member",
) -> Union[np.ndarray, xr.DataArray]:
    """Computes rank histogram counts via monet-stats.

    Parameters
    ----------
    ensemble : Union[np.ndarray, xr.DataArray]
        Ensemble data. If xarray, it must have a dimension named `member_dim`.
        For ndarray-like inputs, members are expected along the last axis.
    observations : Union[np.ndarray, xr.DataArray]
        Observation data.
    member_dim : str, optional
        The name of the ensemble member dimension (xarray only), by default "member".

    Returns
    -------
    Union[np.ndarray, xr.DataArray]
        Array or DataArray of counts for each rank (length n_members + 1).

    Examples
    --------
    >>> import numpy as np
    >>> ens = np.array([[1, 5], [2, 4], [3, 3]])
    >>> obs = np.array([2, 3, 4])
    >>> compute_rank_histogram(ens, obs)
    array([0, 2, 1])
    """
    # For ndarray-like inputs, use the last axis as members (N, M) -> axis=-1.
    axis: Union[int, str] = member_dim if isinstance(ensemble, xr.DataArray) else -1
    res = monet_stats.rank_histogram(ensemble, observations, axis=axis)

    if (
        da is not None
        and isinstance(ensemble, da.Array)
        and not hasattr(res, "compute")
    ):
        res_np = np.asarray(res)
        res = da.from_array(res_np, chunks=(len(res_np),))

    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(
            res,
            f"Computed rank histogram (dimension-aware, member_dim={member_dim})",
        )
    return res


def compute_rev(
    hits: Union[float, np.ndarray, xr.DataArray],
    misses: Union[float, np.ndarray, xr.DataArray],
    fa: Union[float, np.ndarray, xr.DataArray],
    cn: Union[float, np.ndarray, xr.DataArray],
    cost_loss_ratios: Union[np.ndarray, xr.DataArray],
    climatology: float | None = None,
) -> Union[np.ndarray, xr.DataArray]:
    """
    Calculates Relative Economic Value (REV).

    REV = (E_clim - E_forecast) / (E_clim - E_perfect)
    Where E is expected expense per event.

    Parameters
    ----------
    hits : Any
        Number of hits (scalar, numpy array, or xarray.DataArray).
    misses : Any
        Number of misses.
    fa : Any
        Number of false alarms.
    cn : Any
        Number of correct negatives.
    cost_loss_ratios : Any
        Array-like of cost/loss ratios [0, 1].
    climatology : float, optional
        Climatological base rate (hits + misses) / n. If None, it is
        calculated from the input contingency table, by default None.

    Returns
    -------
    Any
        Calculated REV. Returns xarray.DataArray if inputs are xarray.
    """
    n = hits + misses + fa + cn

    if climatology is not None:
        s = climatology
    else:
        s = (hits + misses) / n

    # Handle alpha broadcasting for Xarray
    is_xarray = any(
        isinstance(x, (xr.DataArray, xr.Dataset))
        for x in [hits, misses, fa, cn, cost_loss_ratios]
    )

    if is_xarray:
        if not isinstance(cost_loss_ratios, (xr.DataArray, xr.Dataset)):
            alpha = xr.DataArray(
                cost_loss_ratios,
                coords={"cost_loss_ratio": cost_loss_ratios},
                dims=["cost_loss_ratio"],
            )
        else:
            alpha = cost_loss_ratios
    else:
        alpha = np.asarray(cost_loss_ratios)

    # Expected Expense for Forecast
    e_fcst = alpha * (hits + fa) / n + misses / n

    # Expected Expense for Climatology
    if is_xarray:
        e_clim = xr.where(alpha < s, alpha, s)
    else:
        e_clim = np.minimum(alpha, s)

    # Expected Expense for Perfect Forecast
    e_perf = alpha * s

    # REV calculation
    numerator = e_clim - e_fcst
    denominator = e_clim - e_perf

    if is_xarray:
        rev = numerator / denominator
        rev = rev.where(denominator != 0, 0)
        return _update_history(rev, "Calculated Relative Economic Value (REV)")

    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )


def compute_crps(
    ensemble: Union[np.ndarray, xr.DataArray],
    observation: Union[np.ndarray, xr.DataArray],
    member_dim: str = "member",
) -> Union[float, np.ndarray, xr.DataArray]:
    """Calculates Continuous Ranked Probability Score (CRPS) via monet-stats.

    Parameters
    ----------
    ensemble : Union[np.ndarray, xr.DataArray]
        Ensemble data. If xarray, it must have a dimension named `member_dim`.
        For numpy arrays, members are expected along axis 0.
    observation : Union[np.ndarray, xr.DataArray]
        Observation data.
    member_dim : str, optional
        The name of the ensemble member dimension (xarray only), by default "member".

    Returns
    -------
    Union[float, np.ndarray, xr.DataArray]
        The calculated CRPS.

    Examples
    --------
    >>> import numpy as np
    >>> ens = np.array([1.0, 2.0, 3.0])
    >>> obs = 2.0
    >>> compute_crps(ens, obs)
    0.2222222222222222
    """
    # monet_stats.CRPS requires an integer axis for numpy; string dim for xarray
    axis: Union[int, str] = member_dim if isinstance(ensemble, xr.DataArray) else 0
    res = monet_stats.CRPS(ensemble, observation, axis=axis)
    if isinstance(res, (xr.DataArray, xr.Dataset)):
        return _update_history(res, f"Calculated CRPS (member_dim={member_dim})")
    return res


def _is_dask_backed(obj: Any) -> bool:
    """True when an array-like input is backed by a Dask array."""
    return da is not None and isinstance(getattr(obj, "data", obj), da.Array)


def _radar_metrics_lazy(obs: Any, mod: Any, metrics: List[str]) -> Dict[str, float]:
    """Radar metrics from bundled graph reductions over finite pairs.

    Every metric is a function of a handful of sums (counts, sums of
    squares/cross-products, absolute/squared differences), so one bundled
    ``dask.compute`` over Dask-backed inputs shares chunk reads instead of
    materializing both fields on the client. Formulas and normalizations
    mirror the eager path (monet-stats definitions on finite-masked pairs).
    """
    o = da.asarray(getattr(obs, "data", obs)).astype(float, copy=False).ravel()
    m = da.asarray(getattr(mod, "data", mod)).astype(float, copy=False).ravel()
    o, m = da.broadcast_arrays(o, m)
    finite = da.isfinite(o) & da.isfinite(m)
    ow = da.where(finite, o, 0.0)
    mw = da.where(finite, m, 0.0)
    diff = mw - ow
    n, so, sm, soo, smm, som, sad, ssd, sao = (
        float(v)
        for v in da.compute(
            finite.sum(),
            ow.sum(),
            mw.sum(),
            (ow * ow).sum(),
            (mw * mw).sum(),
            (ow * mw).sum(),
            da.abs(diff).sum(),
            (diff * diff).sum(),
            da.abs(ow).sum(),
        )
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_o = so / n if n else np.nan
        mean_m = sm / n if n else np.nan
        var_o = max(soo / n - mean_o**2, 0.0) if n else np.nan
        var_m = max(smm / n - mean_m**2, 0.0) if n else np.nan
        cov = som / n - mean_o * mean_m if n else np.nan
        if n >= 2 and var_o > 0 and var_m > 0:
            r = cov / np.sqrt(var_o * var_m)
        else:
            r = 0.0
        rmse = np.sqrt(ssd / n) if n else np.nan
        mae = sad / n if n else np.nan
        nmb = 100.0 * (sm - so) / so if so != 0 else np.nan
        nme = 100.0 * sad / so if so != 0 else np.nan

        raw: Dict[str, float] = {}
        for metric in metrics:
            mkey = metric.upper()
            if mkey == "R":
                raw[mkey] = np.clip((r + 1) / 2, 0, 1)
            elif mkey == "NMB":
                raw[mkey] = np.clip(1 - abs(nmb) / 100.0, 0, 1)
            elif mkey == "NME":
                raw[mkey] = np.clip(1 - nme / 100.0, 0, 1)
            elif mkey == "RMSE":
                obs_std = np.sqrt(var_o) if var_o > 0 else 1.0
                raw[mkey] = np.clip(1 - min(rmse / obs_std, 1), 0, 1)
            elif mkey == "MAE":
                obs_mean = sao / n if n and sao / n > 0 else 1.0
                raw[mkey] = np.clip(1 - min(mae / obs_mean, 1), 0, 1)
            elif mkey == "E1":
                denom = float(da.where(finite, da.abs(o - mean_o), 0.0).sum().compute())
                val = 1.0 - (sad / denom)
                val = (
                    1.0 if sad == 0 and denom == 0 else (-np.inf if denom == 0 else val)
                )
                raw[mkey] = np.clip(val, 0, 1)
            elif mkey == "D1":
                denom = float(
                    da.where(
                        finite, (da.abs(m - mean_o) + da.abs(o - mean_o)) ** 2, 0.0
                    )
                    .sum()
                    .compute()
                )
                if sad == 0 and denom == 0:
                    val = 1.0
                elif denom == 0:
                    val = np.nan
                else:
                    val = 1.0 - ssd / denom
                raw[mkey] = np.clip(val, 0, 1)
            elif mkey == "KGE":
                alpha = np.sqrt(var_m) / np.sqrt(var_o)
                beta = mean_m / mean_o
                val = 1.0 - np.sqrt(
                    (r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2
                )
                raw[mkey] = np.clip((val + 1) / 2, 0, 1)
            elif mkey == "CCC":
                val = 2 * cov / (var_o + var_m + (mean_o - mean_m) ** 2)
                raw[mkey] = np.clip((val + 1) / 2, 0, 1)
            else:
                raw[mkey] = 0.0
    return raw


def compute_radar_metrics(
    obs: Union[np.ndarray, xr.DataArray],
    mod: Union[np.ndarray, xr.DataArray],
    metrics: Optional[List[str]] = None,
) -> xr.Dataset:
    """Compute normalized performance metrics for a radar (spider) chart.

    All metrics are normalized to a 0-1 scale where 1 is perfect performance.

    Parameters
    ----------
    obs : array-like
        Observed values.
    mod : array-like
        Model/forecast values.
    metrics : list of str, optional
        Metrics to compute. Defaults to ['R', 'NMB', 'NME', 'RMSE', 'MAE'].

    Returns
    -------
    xr.Dataset
        Dataset with one variable per metric, normalized to [0, 1].
    """
    if metrics is None:
        metrics = ["R", "NMB", "NME", "RMSE", "MAE", "d1", "E1", "KGE", "CCC"]

    if _is_dask_backed(obs) or _is_dask_backed(mod):
        result = _radar_metrics_lazy(obs, mod, metrics)
        ds = xr.Dataset({k: xr.DataArray(v) for k, v in result.items()})
        return _update_history(ds, "Calculated radar metrics")

    obs_arr = np.asarray(obs).ravel()
    mod_arr = np.asarray(mod).ravel()

    # Remove NaN pairs
    mask = np.isfinite(obs_arr) & np.isfinite(mod_arr)
    obs_c = obs_arr[mask]
    mod_c = mod_arr[mask]

    result = {}

    for metric in metrics:
        m = metric.upper()
        if m == "R":
            val = float(compute_corr(obs_c, mod_c))
            # R ranges from -1 to 1; normalize to 0-1
            result[m] = np.clip((val + 1) / 2, 0, 1)
        elif m == "NMB":
            val = float(compute_nmb(obs_c, mod_c))
            # NMB is a percentage (e.g. 3.3 = 3.3%); 0% is perfect, ±100% is worst
            result[m] = np.clip(1 - abs(val) / 100.0, 0, 1)
        elif m == "NME":
            val = float(compute_nme(obs_c, mod_c))
            # NME is a percentage (always >= 0); 0% is perfect, 100%+ is worst
            result[m] = np.clip(1 - val / 100.0, 0, 1)
        elif m == "RMSE":
            val = float(compute_rmse(obs_c, mod_c))
            obs_std = float(np.std(obs_c)) if np.std(obs_c) > 0 else 1.0
            # Normalize by obs std deviation; RMSE/std < 1 is good
            result[m] = np.clip(1 - min(val / obs_std, 1), 0, 1)
        elif m == "MAE":
            val = float(compute_mae(obs_c, mod_c))
            obs_mean = (
                float(np.mean(np.abs(obs_c))) if np.mean(np.abs(obs_c)) > 0 else 1.0
            )
            result[m] = np.clip(1 - min(val / obs_mean, 1), 0, 1)
        elif m == "E1":
            val = float(monet_stats.E1(obs_c, mod_c))
            # E1 (modified IOA): ranges 0-1, already normalized
            result[m] = np.clip(val, 0, 1)
        elif m == "D1":
            val = float(monet_stats.IOA(obs_c, mod_c))
            # IOA ranges 0-1, already normalized
            result[m] = np.clip(val, 0, 1)
        elif m == "KGE":
            val = float(monet_stats.KGE(obs_c, mod_c))
            # KGE: 1 is perfect, can be negative; normalize [-1,1] -> [0,1]
            result[m] = np.clip((val + 1) / 2, 0, 1)
        elif m == "CCC":
            val = float(monet_stats.CCC(obs_c, mod_c))
            # CCC ranges -1 to 1; normalize to 0-1
            result[m] = np.clip((val + 1) / 2, 0, 1)
        else:
            result[m] = 0.0

    ds = xr.Dataset({k: xr.DataArray(v) for k, v in result.items()})
    return _update_history(ds, "Calculated radar metrics")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
__all__ = [
    # Local compute wrappers
    "compute_pod",
    "compute_far",
    "compute_success_ratio",
    "compute_csi",
    "compute_frequency_bias",
    "compute_pofd",
    "compute_bias",
    "compute_binned_bias",
    "compute_rmse",
    "compute_mae",
    "compute_mfb",
    "compute_mfe",
    "compute_nmb",
    "compute_nme",
    "compute_corr",
    "compute_auc",
    "compute_reliability_curve",
    "compute_brier_score_components",
    "compute_rank_histogram",
    "compute_rev",
    "compute_crps",
    "compute_radar_metrics",
    # All public symbols from monet_stats
    *monet_stats.__all__,
]
