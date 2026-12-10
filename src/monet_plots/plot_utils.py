import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

# Optional xarray import - will be used if available
try:
    import xarray as xr
except ImportError:
    xr = None


def set_concise_time_axis(ax, timezone=None):
    """Use compact labels and preserve date context on a datetime axis."""
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter

    locator = AutoDateLocator(tz=timezone, minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(ConciseDateFormatter(locator, tz=timezone))


def _materialize_dask_table(data: Any) -> pd.DataFrame | None:
    """Adapt native Dask collections at a pandas table boundary."""
    if not hasattr(data, "__dask_graph__"):
        return None

    try:
        from dask.array import Array
    except ImportError:
        return None

    if isinstance(data, Array):
        return _convert_array_to_dataframe(data)

    try:
        from dask.dataframe import DataFrame, Series
    except ImportError:
        return None

    if isinstance(data, DataFrame):
        return data.compute()
    if isinstance(data, Series):
        return data.compute().to_frame()
    return None


def to_dataframe(data: Any) -> pd.DataFrame:
    """
    Convert input data to a pandas DataFrame.

    Args:
        data: pandas DataFrame, xarray DataArray or Dataset, NumPy array,
              or a Dask DataFrame, Series, or array. Dask collections are
              computed here because the result is an in-memory table.

    Returns:
        A pandas DataFrame.

    Raises:
        TypeError: If the input data type is not supported.
    """
    if isinstance(data, pd.DataFrame):
        return data

    if xr is not None and isinstance(data, (xr.DataArray, xr.Dataset)):
        return data.to_dataframe()

    if isinstance(data, np.ndarray):
        return _convert_array_to_dataframe(data)

    dask_table = _materialize_dask_table(data)
    if dask_table is not None:
        return dask_table

    if hasattr(data, "to_dataframe"):
        return data.to_dataframe()

    raise TypeError(f"Unsupported data type: {type(data).__name__}")


def _validate_spatial_plot_params(kwargs):
    """Validate parameters specific to SpatialPlot."""
    if "discrete" in kwargs:
        discrete = kwargs["discrete"]
        if not isinstance(discrete, bool):
            raise TypeError(
                f"discrete parameter must be boolean, got {type(discrete).__name__}"
            )

    if "ncolors" in kwargs:
        ncolors = kwargs["ncolors"]
        if not isinstance(ncolors, int):
            raise TypeError(
                f"ncolors parameter must be integer, got {type(ncolors).__name__}"
            )
        if ncolors <= 0 or ncolors > 1000:
            raise ValueError(
                f"ncolors parameter must be between 1 and 1000, got {ncolors}"
            )

    _validate_plotargs(kwargs.get("plotargs"))


def _validate_timeseries_plot_params(kwargs):
    """Validate parameters specific to TimeSeriesPlot."""
    if "x" in kwargs:
        x = kwargs["x"]
        if not isinstance(x, str):
            raise TypeError(f"x parameter must be string, got {type(x).__name__}")

    if "y" in kwargs:
        y = kwargs["y"]
        if not isinstance(y, str):
            raise TypeError(f"y parameter must be string, got {type(y).__name__}")

    _validate_plotargs(kwargs.get("plotargs"))
    _validate_fillargs(kwargs.get("fillargs"))


def _validate_plotargs(plotargs):
    """Validate plotargs parameter."""
    if plotargs is not None:
        if not isinstance(plotargs, dict):
            raise TypeError(
                f"plotargs parameter must be dict, got {type(plotargs).__name__}"
            )

        if "cmap" in plotargs:
            cmap = plotargs["cmap"]
            if not isinstance(cmap, str):
                raise TypeError(f"colormap must be string, got {type(cmap).__name__}")


def _validate_fillargs(fillargs):
    """Validate fillargs parameter."""
    if fillargs is not None:
        if not isinstance(fillargs, dict):
            raise TypeError(
                f"fillargs parameter must be dict, got {type(fillargs).__name__}"
            )

        if "alpha" in fillargs:
            alpha = fillargs["alpha"]
            if not isinstance(alpha, (int, float)):
                raise TypeError(f"alpha must be numeric, got {type(alpha).__name__}")
            if not 0 <= alpha <= 1:
                raise ValueError(f"alpha must be between 0 and 1, got {alpha}")


def validate_plot_parameters(plot_class: str, method: str, **kwargs) -> None:
    """
    Validate parameters for plot methods.

    Args:
        plot_class: The plot class name
        method: The method name
        **kwargs: Parameters to validate

    Raises:
        TypeError: If parameter types are invalid
        ValueError: If parameter values are invalid
    """
    if plot_class == "SpatialPlot" and method == "plot":
        _validate_spatial_plot_params(kwargs)
    elif plot_class == "TimeSeriesPlot" and method == "plot":
        _validate_timeseries_plot_params(kwargs)


def validate_data_array(data: Any, required_dims: Optional[list] = None) -> None:
    """
    Validate data array parameters.

    Args:
        data: Data to validate
        required_dims: List of required dimension names

    Raises:
        TypeError: If data type is invalid
        ValueError: If data dimensions are invalid
    """
    if data is None:
        raise ValueError("data cannot be None")

    # Check if data has required attributes
    if not hasattr(data, "shape"):
        raise TypeError("data must have a shape attribute")

    if required_dims:
        if not hasattr(data, "dims"):
            raise TypeError("data must have dims attribute for dimension validation")

        for dim in required_dims:
            if dim not in data.dims:
                raise ValueError(
                    f"required dimension '{dim}' not found in data dimensions {data.dims}"
                )


def validate_dataframe(df: Any, required_columns: Optional[list] = None) -> None:
    """
    Validate DataFrame parameters.

    Args:
        df: DataFrame to validate
        required_columns: List of required column names

    Raises:
        TypeError: If DataFrame type is invalid
        ValueError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValueError("DataFrame cannot be None")

    if not hasattr(df, "columns"):
        raise TypeError("object must have columns attribute")

    if required_columns:
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"missing required columns: {missing_columns}")

    if len(df) == 0:
        raise ValueError("DataFrame cannot be empty")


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
    if xr is not None and isinstance(obj, (xr.DataArray, xr.Dataset)):
        history = obj.attrs.get("history", "")
        new_history = f"{msg} (monet-plots); {history}".strip("; ")
        obj.attrs["history"] = new_history
    return obj


def _try_xarray_conversion(data: Any) -> Any:
    """Internal helper to convert data to xarray if possible."""
    if xr is None:
        return None
    if isinstance(data, (xr.DataArray, xr.Dataset)):
        return data
    # Check for common xarray-compatible objects
    if hasattr(data, "to_xarray"):
        try:
            return data.to_xarray()
        except (AttributeError, TypeError, ValueError):
            return None
    return None


def _convert_array_to_dataframe(data: Any) -> pd.DataFrame:
    """Give NumPy and Dask arrays identical generated column names."""
    if data.ndim not in (1, 2):
        kind = "numpy" if isinstance(data, np.ndarray) else "Dask"
        raise ValueError(
            f"{kind} array with {data.ndim} dimensions not supported for DataFrame conversion"
        )
    if not isinstance(data, np.ndarray):
        data = data.compute()
    width = 1 if data.ndim == 1 else data.shape[1]
    return pd.DataFrame(data, columns=[f"col_{i}" for i in range(width)])


def _normalize_data(data: Any, prefer_xarray: bool = True) -> Any:
    """
    Normalize input data to a standardized format.

    This function intelligently handles different input types:
    - xarray DataArray/Dataset: returned as-is
    - pandas DataFrame: returned as-is
    - NumPy array: converted to DataFrame
    - Dask tables and arrays: materialized as DataFrames
    - Other types: converted to xarray if prefer_xarray=True, else DataFrame

    Args:
        data: Input data of various types
        prefer_xarray: If True, attempts to convert non-pandas objects to xarray.
                      If False, returns pandas objects as-is and converts others to DataFrame.

    Returns:
        Either an xarray DataArray, xarray Dataset, or pandas DataFrame

    Raises:
        TypeError: If the input data type is not supported
    """
    # Check if data is already a desired format
    if xr is not None and isinstance(data, (xr.DataArray, xr.Dataset)):
        return data

    if isinstance(data, pd.DataFrame):
        return data

    dask_table = _materialize_dask_table(data)
    if dask_table is not None:
        return dask_table

    # If xarray is preferred and available, try it
    if prefer_xarray and xr is not None:
        xarray_result = _try_xarray_conversion(data)
        if xarray_result is not None:
            return xarray_result

    # Check if data is numpy array
    if isinstance(data, np.ndarray):
        return _convert_array_to_dataframe(data)

    # Fall back to existing to_dataframe logic for backward compatibility
    return to_dataframe(data)


def normalize_data(data: Any, prefer_xarray: bool = True) -> Any:
    """
    Normalize plot-owned data, copying metadata without computing lazy arrays.

    Args:
        data: Input data of various types
        prefer_xarray: Try xarray conversion for otherwise unrecognized data.
                      Existing xarray objects remain native and lazy. Native
                      Dask tables and arrays materialize as pandas DataFrames.

    Returns:
        Either an xarray DataArray, xarray Dataset, or pandas DataFrame
    """
    result = _normalize_data(data, prefer_xarray=prefer_xarray)
    if isinstance(result, (xr.DataArray, xr.Dataset)):
        return result.copy(deep=False)
    if isinstance(result, pd.DataFrame):
        return result.copy()
    return result


def is_dask(obj: Any) -> bool:
    """Check if an object is a dask-backed array or xarray."""
    if obj is None:
        return False
    try:
        import dask.array as da

        if isinstance(obj, da.Array):
            return True
        if hasattr(obj, "data") and isinstance(obj.data, da.Array):
            return True
        if hasattr(obj, "__dask_graph__") or (
            hasattr(obj, "data") and hasattr(obj.data, "__dask_graph__")
        ):
            return True
    except ImportError:
        pass
    return False


def is_cubed(obj: Any) -> bool:
    """Check if an object is a cubed-backed array or xarray."""
    if obj is None:
        return False
    try:
        import cubed

        if isinstance(obj, cubed.Array):
            return True
        if hasattr(obj, "data") and isinstance(obj.data, cubed.Array):
            return True
    except ImportError:
        pass
    return False


def is_lazy(obj: Any) -> bool:
    """Check if an object is a lazy array (Dask or Cubed)."""
    if obj is None:
        return False
    if hasattr(obj, "chunks") and obj.chunks is not None:
        return True
    if (
        hasattr(obj, "data")
        and hasattr(obj.data, "chunks")
        and obj.data.chunks is not None
    ):
        return True
    return is_dask(obj) or is_cubed(obj)


def compute(*objs: Any) -> Any:
    """Compute multiple lazy objects (xarray, dask, or cubed) simultaneously."""
    if not objs:
        return ()

    valid_objs = [obj for obj in objs if obj is not None]
    if not valid_objs:
        return objs if len(objs) > 1 else objs[0]

    # Check for Cubed
    try:
        import cubed

        if any(
            is_lazy(obj)
            and (
                isinstance(obj, cubed.Array)
                or (hasattr(obj, "data") and isinstance(obj.data, cubed.Array))
            )
            for obj in valid_objs
        ):
            res = cubed.compute(*objs)
            return res if len(objs) > 1 else res[0]
    except ImportError:
        pass

    # Check for Dask
    try:
        import dask

        if any(
            is_dask(obj)
            or (xr is not None and isinstance(obj, (xr.DataArray, xr.Dataset)))
            for obj in valid_objs
        ):
            res = dask.compute(*objs)
            return res if len(objs) > 1 else res[0]
    except ImportError:
        pass

    # Generic fallback
    results = []
    for obj in objs:
        if obj is not None and hasattr(obj, "compute"):
            results.append(obj.compute())
        else:
            results.append(obj)
    return tuple(results) if len(results) > 1 else results[0]


def coarsen_for_display(field: Any, max_dim: int = 2048) -> Any:
    """Block-mean coarsen a field's last two dimensions for display only.

    This is a display-only aggregation: the input field is never modified
    and the returned object is a new (still lazy, for lazy inputs) field
    whose last two dimensions are reduced by integer block-mean factors
    ``ceil(size / max_dim)`` per dimension, so each coarsened dimension is
    at most ``max_dim`` long. Fields whose last two dimensions already fit
    within ``max_dim`` (including fields with fewer than two dimensions)
    are returned unchanged (the identical object).

    Block means attenuate extrema: a single-pixel minimum or maximum is
    averaged with its neighbours, so the coarsened field's range is
    narrower than the original field's range. Callers that need colour
    limits matching the original data must compute them from the original
    field, not from the coarsened result. Incomplete trailing blocks are
    padded and averaged over their valid (non-NaN) cells
    (``boundary="pad"`` with ``skipna=True``), so edge cells are retained
    rather than dropped. Coordinates of the result are block averages;
    callers should retain georeferencing (e.g. an image extent) computed
    from the original field.

    Parameters
    ----------
    field : xarray.DataArray or xarray.Dataset
        Field to coarsen along its last two dimensions.
    max_dim : int, default 2048
        Maximum permitted length of each of the last two dimensions.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        The original field unchanged, or a new block-mean coarsened field.
    """
    if max_dim < 1:
        raise ValueError(f"max_dim must be at least 1, got {max_dim}")
    if xr is None:
        return field
    if isinstance(field, xr.DataArray):
        dims, shape = field.dims, field.shape
    elif isinstance(field, xr.Dataset) and field.data_vars:
        reference = field[next(iter(field.data_vars))]
        dims, shape = reference.dims, reference.shape
    else:
        return field
    if len(shape) < 2 or max(shape[-2:]) <= max_dim:
        return field
    factors = {}
    for dim, size in zip(dims[-2:], shape[-2:], strict=True):
        factor = -(-size // max_dim)  # ceil(size / max_dim)
        if factor > 1:
            factors[dim] = factor
    if not factors:
        return field
    try:
        return field.coarsen(factors, boundary="pad").mean(skipna=True)
    except TypeError:
        # Older xarray: DataArrayCoarsen.mean() takes no ``skipna`` argument
        # and always skips NaNs, which matches the behaviour requested here.
        return field.coarsen(factors, boundary="pad").mean()


def get_plot_kwargs(cmap: Any = None, norm: Any = None, **kwargs: Any) -> dict:
    """
    Helper to prepare keyword arguments for plotting functions.

    This function handles cases where `cmap` might be a tuple of
    (colormap, norm) returned by the scaling tools in `colorbars.py`.

    Parameters
    ----------
    cmap : Any, optional
        Colormap name, object, or (colormap, norm) tuple.
    norm : Any, optional
        Normalization object.
    **kwargs : Any
        Additional keyword arguments.

    Returns
    -------
    dict
        A dictionary of keyword arguments suitable for matplotlib plotting functions.
    """
    if isinstance(cmap, tuple) and len(cmap) == 2:
        kwargs["cmap"] = cmap[0]
        kwargs["norm"] = cmap[1]
    elif cmap is not None:
        kwargs["cmap"] = cmap

    if norm is not None:
        kwargs["norm"] = norm

    # If norm is present and not None, vmin and vmax should not be in kwargs
    # for many matplotlib functions (e.g., scatter, imshow).
    if kwargs.get("norm") is not None:
        kwargs.pop("vmin", None)
        kwargs.pop("vmax", None)

    return kwargs


def _dynamic_fig_size(obj):
    """Try to determine a generic figure size based on the shape of obj

    Parameters
    ----------
    obj : A 2D xarray DataArray
        Description of parameter `obj`.

    Returns
    -------
    type
        Description of returned object.

    """
    scale = 1.0  # Default scale

    if "x" in obj.dims:
        nx, ny = len(obj.x), len(obj.y)
        scale = float(ny) / float(nx)
    elif "latitude" in obj.dims:
        nx, ny = len(obj.longitude), len(obj.latitude)
        scale = float(ny) / float(nx)
    elif "lat" in obj.dims:
        nx, ny = len(obj.lon), len(obj.lat)
        scale = float(ny) / float(nx)

    figsize = (10, 10 * scale)
    return figsize


def get_logo_path(name: str = "monet_plots.png") -> str:
    """
    Get the path to a bundled logo asset.

    Parameters
    ----------
    name : str, optional
        The name of the logo file, by default "monet_plots.png".

    Returns
    -------
    str
        The full path to the logo file.
    """
    import os

    return os.path.join(os.path.dirname(__file__), "assets", name)


def _set_outline_patch_alpha(ax, alpha=0):
    """Set the transparency of map outline patches for Cartopy GeoAxes.

    This function attempts multiple methods to set the alpha (transparency) of
    map outlines when using Cartopy, handling different versions and configurations.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        The axes object whose outline transparency should be modified.
    alpha : float, default 0
        Alpha value between 0 (fully transparent) and 1 (fully opaque).

    Notes
    -----
    The function tries multiple approaches to accommodate different Cartopy versions
    and configurations. If all attempts fail, a warning is issued.
    """
    for f in [
        lambda alpha: ax.axes.outline_patch.set_alpha(alpha),
        lambda alpha: ax.outline_patch.set_alpha(alpha),
        lambda alpha: ax.spines["geo"].set_alpha(alpha),
    ]:
        try:
            f(alpha)
        except AttributeError:
            continue
        else:
            break
    else:
        warnings.warn("unable to set outline_patch alpha", stacklevel=2)
