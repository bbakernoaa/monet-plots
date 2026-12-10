from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd
import xarray as xr

from ..plot_utils import _update_history, compute, is_dask, is_lazy, normalize_data
from .base import BasePlot

if t.TYPE_CHECKING:
    from matplotlib.axes import Axes


def _histogram2d_block(wd_block, ws_block, dir_edges, speed_edges):
    """Reduce one aligned block pair to 2D histogram counts."""
    if wd_block.size == 0 or ws_block.size == 0:
        return np.zeros((len(dir_edges) - 1, len(speed_edges) - 1))
    counts, _, _ = np.histogram2d(
        np.ravel(wd_block),
        np.ravel(ws_block),
        bins=[dir_edges, speed_edges],
    )
    return counts


def _merge_histogram_counts(parts):
    """Sum partial histograms; counts are integer-valued, so this is exact."""
    if len(parts) == 1:
        return parts[0]
    return np.sum(parts, axis=0)


class Windrose(BasePlot):
    """Windrose plot class for static and interactive visualizations."""

    def __init__(
        self,
        *,
        wd: np.ndarray | xr.DataArray | pd.Series,
        ws: np.ndarray | xr.DataArray | pd.Series,
        **kwargs: t.Any,
    ) -> None:
        """Initialize Windrose Plot.

        Parameters
        ----------
        wd : numpy.ndarray or xarray.DataArray or pandas.Series
            Wind direction data (degrees, 0-360).
        ws : numpy.ndarray or xarray.DataArray or pandas.Series
            Wind speed data.
        **kwargs : Any
            Keyword arguments passed to the parent class.
        """
        if "subplot_kw" not in kwargs:
            kwargs["subplot_kw"] = {"projection": "polar"}
        elif "projection" not in kwargs["subplot_kw"]:
            kwargs["subplot_kw"]["projection"] = "polar"

        super().__init__(**kwargs)

        if self.ax is None:
            self.ax = self.fig.add_subplot(projection="polar")

        from matplotlib.projections.polar import PolarAxes

        if not isinstance(self.ax, PolarAxes):
            raise ValueError("Windrose plot requires a polar axis.")

        self.wd = normalize_data(wd)
        self.ws = normalize_data(ws)

    def _compute_windrose_histogram(
        self,
        *,
        bins: int | np.ndarray = 16,
        rose_bins: int | np.ndarray = 5,
        percentage: bool = False,
    ) -> t.Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute the 2D histogram for the windrose."""
        if isinstance(bins, int):
            dir_edges = np.linspace(0, 360, bins + 1)
        else:
            dir_edges = bins

        if isinstance(rose_bins, int):
            ws_min, ws_max = compute(self.ws.min(), self.ws.max())
            ws_min = float(np.min(np.asarray(ws_min)))
            ws_max = float(np.max(np.asarray(ws_max)))
            speed_edges = np.linspace(ws_min, ws_max, rose_bins + 1)
        else:
            speed_edges = rose_bins

        if is_lazy(self.wd) or is_lazy(self.ws):
            wd_data = (self.wd.data if hasattr(self.wd, "data") else self.wd).ravel()
            ws_data = (self.ws.data if hasattr(self.ws, "data") else self.ws).ravel()

            if is_dask(self.wd) or is_dask(self.ws):
                import dask.array as da
                from dask import delayed

                # Ravel first to preserve the pairing semantics of
                # histogram2d on the flattened inputs, then align chunks
                # so wd/ws blocks line up 1:1 for delayed zip.
                wd_flat = wd_data.ravel()
                ws_flat = ws_data.ravel()

                wd_is_dask = isinstance(wd_flat, da.Array)
                ws_is_dask = isinstance(ws_flat, da.Array)

                if wd_flat.size == ws_flat.size:
                    # Rechunk ws to wd's chunks; if wd is the eager side,
                    # convert it to ws's dask chunks instead.
                    canonical_chunks = None
                    if wd_is_dask:
                        canonical_chunks = wd_flat.chunks
                    elif ws_is_dask:
                        canonical_chunks = ws_flat.chunks
                    if canonical_chunks is not None:
                        if not wd_is_dask:
                            wd_flat = da.from_array(
                                np.asarray(wd_flat), chunks=canonical_chunks
                            )
                        if not ws_is_dask:
                            ws_flat = da.from_array(
                                np.asarray(ws_flat), chunks=canonical_chunks
                            )
                        elif ws_flat.chunks != wd_flat.chunks:
                            ws_flat = ws_flat.rechunk(wd_flat.chunks)
                    else:
                        wd_flat, ws_flat = da.broadcast_arrays(wd_flat, ws_flat)
                else:
                    # Flattening left different lengths (e.g. a size-1 side);
                    # broadcast 1-D arrays, then align ws chunks to wd.
                    if not wd_is_dask:
                        wd_flat = da.from_array(np.asarray(wd_flat))
                    if not ws_is_dask:
                        ws_flat = da.from_array(np.asarray(ws_flat))
                    wd_flat, ws_flat = da.broadcast_arrays(wd_flat, ws_flat)
                    if ws_flat.chunks != wd_flat.chunks:
                        ws_flat = ws_flat.rechunk(wd_flat.chunks)

                if wd_flat.size == 0:
                    h = np.zeros((len(dir_edges) - 1, len(speed_edges) - 1))
                else:
                    blocks = zip(
                        wd_flat.to_delayed().ravel(),
                        ws_flat.to_delayed().ravel(),
                        strict=True,
                    )
                    partials = [
                        delayed(_histogram2d_block)(
                            wd_block, ws_block, dir_edges, speed_edges
                        )
                        for wd_block, ws_block in blocks
                    ]
                    # Bound fan-in and keep raw block outputs out of the
                    # final compute result (cf. _lazy_bin_summary).
                    while len(partials) > 1:
                        partials = [
                            delayed(_merge_histogram_counts)(partials[i : i + 8])
                            for i in range(0, len(partials), 8)
                        ]
                    h = (
                        partials[0].compute()
                        if partials
                        else np.zeros((len(dir_edges) - 1, len(speed_edges) - 1))
                    )
            else:
                wd_eager, ws_eager = compute(wd_data, ws_data)
                h, _, _ = np.histogram2d(
                    wd_eager, ws_eager, bins=[dir_edges, speed_edges]
                )
        else:
            wd_data = np.asarray(self.wd).ravel()
            ws_data = np.asarray(self.ws).ravel()
            h, _, _ = np.histogram2d(wd_data, ws_data, bins=[dir_edges, speed_edges])

        total = h.sum()
        if total > 0:
            h = h / total
            if percentage:
                h = h * 100

        return h, dir_edges, speed_edges

    def plot(
        self,
        *,
        bins: int | np.ndarray = 16,
        rose_bins: int | np.ndarray = 5,
        **kwargs: t.Any,
    ) -> "Axes":
        """Generate the windrose plot (Track A)."""
        _update_history(self.wd, "Plotted Windrose (direction)")
        _update_history(self.ws, "Plotted Windrose (speed)")

        h, dir_edges, speed_edges = self._compute_windrose_histogram(
            bins=bins, rose_bins=rose_bins, percentage=False
        )

        h_cumsum = np.cumsum(h, axis=1)

        angles = np.deg2rad(dir_edges[:-1])
        num_bins = dir_edges.size - 1
        width = 2 * np.pi / num_bins

        self.ax.set_theta_zero_location("N")
        self.ax.set_theta_direction(-1)

        r_max = h_cumsum[:, -1].max()
        r_ticks = np.linspace(0.2, 1.0, 5) * r_max
        r_labels = [f"{val * 100:.0f}%" for val in r_ticks]

        self.ax.set_rgrids(r_ticks, labels=r_labels, angle=180)

        for i in range(h_cumsum.shape[1] - 1, -1, -1):
            label = f"{speed_edges[i]:.1f} - {speed_edges[i + 1]:.1f}"
            self.ax.bar(
                angles + width / 2,
                h_cumsum[:, i],
                width=width,
                label=label,
                **kwargs,
            )

        self.ax.legend(title="Wind Speed", loc="lower left", bbox_to_anchor=(1.1, 0))
        return self.ax

    def hvplot(
        self,
        *,
        bins: int | np.ndarray = 16,
        rose_bins: int | np.ndarray = 5,
        **kwargs: t.Any,
    ) -> t.Any:
        """Generate an interactive windrose plot (Track B)."""
        try:
            import hvplot.pandas  # noqa: F401
        except ImportError:
            raise ImportError(
                "hvplot and holoviews are required for interactive plotting."
            )

        _update_history(self.wd, "Plotted Windrose (direction)")
        _update_history(self.ws, "Plotted Windrose (speed)")

        h, dir_edges, speed_edges = self._compute_windrose_histogram(
            bins=bins, rose_bins=rose_bins, percentage=True
        )

        angles = dir_edges[:-1]
        speed_labels = [
            f"{speed_edges[i]:.1f}-{speed_edges[i + 1]:.1f}"
            for i in range(len(speed_edges) - 1)
        ]

        df_list = []
        for i, label in enumerate(speed_labels):
            temp_df = pd.DataFrame(
                {"angle": angles, "percentage": h[:, i], "speed": label}
            )
            df_list.append(temp_df)

        df = pd.concat(df_list)
        df["angle"] = np.deg2rad(df["angle"])

        return df.hvplot.scatter(
            x="angle",
            y="percentage",
            by="speed",
            polar=True,
            xlabel="Direction (deg)",
            ylabel="Frequency (%)",
            **kwargs,
        )
