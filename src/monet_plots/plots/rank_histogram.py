from math import ceil
from typing import Any, Optional

import numpy as np
from matplotlib.ticker import PercentFormatter

from ..plot_utils import to_dataframe, validate_dataframe
from .base import BasePlot, figure_style

try:
    import dask.array as da
except ImportError:  # pragma: no cover
    da = None


class RankHistogramPlot(BasePlot):
    """
    Rank Histogram (Talagrand Diagram).

    Visualizes the distribution of observation ranks within an ensemble.

    Functional Requirements:
    1. Plot bar chart of rank frequencies.
    2. Draw horizontal line for "Perfect Flatness" (uniform distribution).
    3. Support normalizing frequencies (relative frequency) or raw counts.
    4. Interpret shapes: U-shape (underdispersed), A-shape (overdispersed), Bias (slope).

    Edge Cases:
    - Unequal ensemble sizes (requires binning or normalization logic, but typically preprocessing handles this).
    - Missing ranks (should be 0 height bars).
    """

    def __init__(self, fig=None, ax=None, **kwargs):
        super().__init__(fig=fig, ax=ax, **kwargs)
        self._owns_axes = fig is None and ax is None

    @figure_style
    def plot(
        self,
        data: Any,
        rank_col: str = "rank",
        n_members: Optional[int] = None,
        label_col: Optional[str] = None,
        normalize: bool = True,
        *,
        facet_col: str | None = None,
        col_wrap: int = 2,
        title: str | None = None,
        **kwargs,
    ):
        """
        Main plotting method.

        Args:
            data (pd.DataFrame, np.ndarray, xr.Dataset, xr.DataArray): Data containing ranks (0 to n_members).
            rank_col (str): Column containing the rank of the observation.
            n_members (Optional[int]): Number of ensemble members (defines n_bins = n_members + 1).
                                      Inferred from max(rank) if None.
            label_col (Optional[str]): Grouping for multiple histograms (e.g., lead times).
            normalize (bool): If True, plot relative frequency; else raw counts.
            facet_col: Draw one panel per group on common rank and frequency scales.
            col_wrap: Maximum number of panel columns.
            title: Figure title for facets, or axes title for a single panel.
            **kwargs: Matplotlib kwargs.
        """
        if facet_col is not None and label_col is not None:
            raise ValueError("Choose either facet_col or label_col.")

        lazy = self._lazy_counts(
            data,
            rank_col,
            n_members,
            label_col or facet_col,
            appearance_order=facet_col is not None,
        )
        if lazy is not None:
            labels, counts, n_members = lazy
            if facet_col is not None:
                self._plot_facets_counts(
                    labels, counts, n_members, normalize, col_wrap, title, kwargs
                )
            else:
                self._plot_lazy_counts(labels, counts, n_members, normalize, title, kwargs)
            return

        df = to_dataframe(data)
        validate_dataframe(df, required_columns=[rank_col])

        if n_members is None:
            n_members = int(df[rank_col].max())

        if facet_col is not None:
            if label_col is not None:
                raise ValueError("Choose either facet_col or label_col.")
            validate_dataframe(df, required_columns=[facet_col, rank_col])
            self._plot_facets(
                df, rank_col, n_members, normalize, facet_col, col_wrap, title, kwargs
            )
            return

        num_bins = n_members + 1

        if normalize:
            expected = 1.0 / num_bins
        else:
            expected = df[rank_col].isin(range(num_bins)).sum() / num_bins

        # TDD Anchor: Validate inputs

        if label_col:
            for name, group in df.groupby(label_col):
                counts = (
                    group[rank_col]
                    .value_counts()
                    .reindex(np.arange(num_bins), fill_value=0)
                )
                total = counts.sum()
                freq = counts / total if normalize else counts
                self.ax.bar(
                    counts.index, freq.values, label=str(name), alpha=0.7, **kwargs
                )
            self.ax.legend()
        else:
            counts = (
                df[rank_col].value_counts().reindex(np.arange(num_bins), fill_value=0)
            )
            total = counts.sum()
            freq = counts / total if normalize else counts
            self.ax.bar(counts.index, freq.values, alpha=0.7, **kwargs)

        # Expected uniform line
        self.ax.axhline(
            expected, color="k", linestyle="--", linewidth=2, label="Expected (Uniform)"
        )
        self.ax.legend()

        # Formatting
        self.ax.set_xlabel("Rank")
        self.ax.set_ylabel("Relative Frequency" if normalize else "Count")
        self.ax.set_xticks(np.arange(n_members + 1))
        self.ax.set_xlim(-0.5, n_members + 0.5)
        self.ax.grid(True, alpha=0.3)
        if self._figure_style is not None:
            self.ax.grid(False, axis="x")
            self.ax.set_axisbelow(True)
            if normalize:
                self.ax.yaxis.set_major_formatter(PercentFormatter(1))
        if title is not None:
            self.ax.set_title(title, loc="left")

        # TDD Anchor: test_normalization: Check sum of frequencies is 1.0.
        # TDD Anchor: test_missing_ranks: Ensure ranks with 0 counts are plotted as 0.

    @staticmethod
    def _lazy_counts(data, rank_col, n_members, group_col, appearance_order=False):
        """Blockwise rank counts for Dask-backed xarray inputs.

        Returns ``(labels, counts, n_members)`` with counts shaped
        ``(n_groups, n_bins)`` (a single group when no grouping column);
        grouped results carry a trailing sentinel row for rows with a
        missing group label so ``expected`` totals match the eager path.
        With ``appearance_order`` (facets) group rows follow the eager
        first-appearance order instead of sorted-label order.
        Only the small counts matrix is computed - the rank field is
        never materialized on the client. Returns None (fall back to the
        eager DataFrame path) for unsupported inputs.
        """
        if da is None:
            return None
        import xarray as xr

        repetitions = 1
        group_da = None
        if isinstance(data, xr.DataArray):
            if data.name != rank_col:
                return None
            rank_da = data
        elif isinstance(data, xr.Dataset):
            if rank_col not in data:
                return None
            rank_da = data[rank_col]
            if group_col is not None:
                if group_col not in data:
                    return None
                group_da = data[group_col]
            used_dims = set(rank_da.dims) | (
                set(group_da.dims) if group_da is not None else set()
            )
            for dim, size in data.sizes.items():
                if dim not in used_dims:
                    repetitions *= size
        else:
            return None
        if not isinstance(getattr(rank_da, "data", None), da.Array):
            return None
        if rank_da.size == 0:
            raise ValueError("DataFrame cannot be empty")

        ranks = rank_da.data.ravel()
        if n_members is None:
            valid = da.isfinite(ranks) & (ranks >= 0) & (ranks == da.floor(ranks))
            n_members = int(da.where(valid, ranks, -1).max().compute())
            if n_members < 0:
                raise ValueError("rank column contains no valid ranks")
        num_bins = n_members + 1

        def _valid_values(block):
            values = np.asarray(block).ravel()
            ok = (
                np.isfinite(values)
                & (values >= 0)
                & (values < num_bins)
                & (values == np.floor(values))
            )
            return values, ok

        def _count_block(block):
            values, ok = _valid_values(block)
            if not ok.any():
                return np.zeros(num_bins, dtype=np.int64)
            return np.bincount(values[ok].astype(np.int64), minlength=num_bins).astype(
                np.int64
            )

        def _tree_sum(partials):
            # Bounded fan-in reduction so raw block outputs do not all land
            # in the final compute result at once.
            from dask import delayed

            while len(partials) > 1:
                partials = [
                    delayed(sum)(partials[i : i + 8])
                    for i in range(0, len(partials), 8)
                ]
            return partials[0].compute()

        if group_col is None:
            from dask import delayed

            partials = [
                delayed(_count_block)(block) for block in ranks.to_delayed()
            ]
            counts = _tree_sum(partials)
            return [None], counts.reshape(1, num_bins) * repetitions, n_members

        if group_da is None or not (
            np.issubdtype(group_da.dtype, np.number) or group_da.dtype == bool
        ):
            return None
        paired_ranks, paired_group = xr.broadcast(rank_da, group_da)
        ranks = paired_ranks.data.ravel()
        groups = paired_group.data.ravel()
        if groups.chunks != ranks.chunks:
            groups = groups.rechunk(ranks.chunks)
        labels_all = da.unique(groups).compute()
        if np.asarray(labels_all).dtype.kind == "f":
            # Only NaN is a missing label (sentinel row); +/-inf are real
            # groups in the eager groupby path and must be kept.
            labels = [label for label in labels_all if not np.isnan(label)]
        else:
            labels = list(labels_all)
        n_groups = len(labels) + 1  # trailing sentinel: missing labels
        label_values = np.asarray(labels)

        def _group_block(rank_block, group_block, offset=None):
            values, ok = _valid_values(rank_block)
            glabels = np.asarray(group_block).ravel()
            if glabels.dtype.kind == "f":
                is_missing = np.isnan(glabels)
            else:
                is_missing = np.zeros(glabels.shape, dtype=bool)
            group_idx = np.where(
                is_missing,
                len(labels),
                np.searchsorted(label_values, glabels),
            )
            out = np.zeros((n_groups, num_bins), dtype=np.int64)
            if ok.any():
                flat = group_idx[ok] * num_bins + values[ok].astype(np.int64)
                out += np.bincount(
                    flat, minlength=n_groups * num_bins
                ).reshape(out.shape)
            if offset is None:
                return out
            # First flat (raveled) occurrence of each group in this block,
            # for facet panels which follow eager first-appearance order.
            firsts = np.full(n_groups, np.iinfo(np.int64).max, dtype=np.int64)
            if group_idx.size:
                present, first_idx = np.unique(group_idx, return_index=True)
                firsts[present] = offset + first_idx.astype(np.int64)
            return out, firsts

        def _combine_group_partials(items):
            counts = sum(item[0] for item in items)
            firsts = items[0][1].copy()
            for item in items[1:]:
                np.minimum(firsts, item[1], out=firsts)
            return counts, firsts

        def _tree_sum_groups(partials):
            from dask import delayed

            while len(partials) > 1:
                merged = []
                for i in range(0, len(partials), 8):
                    chunk = partials[i : i + 8]
                    merged.append(
                        delayed(_combine_group_partials)(chunk)
                        if len(chunk) > 1
                        else chunk[0]
                    )
                partials = merged
            return partials[0].compute()

        from dask import delayed

        rank_blocks = ranks.to_delayed()
        group_blocks = groups.to_delayed()
        if appearance_order:
            offsets = np.cumsum(
                [0] + [int(c) for c in groups.chunks[0][:-1]], dtype=np.int64
            )
            partials = [
                delayed(_group_block)(rank_block, group_block, int(offset))
                for (rank_block, group_block), offset in zip(
                    zip(rank_blocks, group_blocks, strict=True), offsets, strict=True
                )
            ]
            counts, firsts = _tree_sum_groups(partials)
            if labels:
                order = np.argsort(firsts[: len(labels)], kind="stable")
                labels = [labels[i] for i in order]
                counts = np.concatenate([counts[order], counts[-1:]], axis=0)
        else:
            partials = [
                delayed(_group_block)(rank_block, group_block)
                for rank_block, group_block in zip(
                    rank_blocks, group_blocks, strict=True
                )
            ]
            counts = _tree_sum(partials)
        return labels, counts * repetitions, n_members

    def _counts_axis_format(self, ax, n_members, normalize):
        ax.set_xlabel("Rank")
        ax.set_ylabel("Relative Frequency" if normalize else "Count")
        ax.set_xticks(np.arange(n_members + 1))
        ax.set_xlim(-0.5, n_members + 0.5)
        ax.grid(True, alpha=0.3)
        if self._figure_style is not None:
            ax.grid(False, axis="x")
            ax.set_axisbelow(True)
            if normalize:
                ax.yaxis.set_major_formatter(PercentFormatter(1))

    def _plot_lazy_counts(
        self, labels, counts, n_members, normalize, title, kwargs
    ):
        num_bins = n_members + 1
        total = counts.sum()
        expected = 1.0 / num_bins if normalize else total / num_bins
        grouped = len(labels) > 1 or (bool(labels) and labels[0] is not None)
        for name, row in zip(labels, counts):
            if normalize:
                freq = np.divide(
                    row.astype(float),
                    row.sum(),
                    out=np.full(num_bins, np.nan),
                    where=row.sum() > 0,
                )
            else:
                freq = row
            if grouped:
                self.ax.bar(
                    np.arange(num_bins), freq, label=str(name), alpha=0.7, **kwargs
                )
            else:
                self.ax.bar(np.arange(num_bins), freq, alpha=0.7, **kwargs)
        self.ax.axhline(
            expected, color="k", linestyle="--", linewidth=2, label="Expected (Uniform)"
        )
        self.ax.legend()
        self._counts_axis_format(self.ax, n_members, normalize)
        if title is not None:
            self.ax.set_title(title, loc="left")

    def _plot_facets_counts(
        self, labels, counts, n_members, normalize, col_wrap, title, options
    ):
        if not self._owns_axes:
            raise ValueError("Facets require a RankHistogramPlot with its own figure.")
        groups = list(zip(labels, counts))
        if not groups or col_wrap < 1:
            raise ValueError(
                "Facets require at least one group and a positive col_wrap."
            )
        num_bins = n_members + 1
        ncols = min(col_wrap, len(groups))
        nrows = ceil(len(groups) / ncols)
        self.fig.clear()
        self.fig.set_layout_engine("constrained")
        axes = self.fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
        for ax, (name, row) in zip(axes.flat, groups):
            self.ax = ax
            sample_count = int(row.sum())
            if normalize:
                freq = np.divide(
                    row.astype(float),
                    row.sum(),
                    out=np.full(num_bins, np.nan),
                    where=row.sum() > 0,
                )
                expected = 1.0 / num_bins
            else:
                freq = row
                expected = sample_count / num_bins
            ax.bar(np.arange(num_bins), freq, alpha=0.7, **options)
            ax.axhline(expected, color="k", linestyle="--", linewidth=2)
            self._counts_axis_format(ax, n_members, normalize)
            ax.set_title(f"{name} · n={sample_count:,}", loc="left")
            ax.label_outer()
        for ax in list(axes.flat)[len(groups) :]:
            ax.set_visible(False)
        self.ax = axes.flat[0]
        heading = title or f"Ensemble rank histograms · {n_members} members"
        self.fig.suptitle(heading + "\nDashed line: expected uniform ranks")

    def _plot_facets(
        self, df, rank_col, n_members, normalize, facet_col, col_wrap, title, options
    ):
        if not self._owns_axes:
            raise ValueError("Facets require a RankHistogramPlot with its own figure.")
        groups = list(df.groupby(facet_col, observed=True, sort=False))
        if not groups or col_wrap < 1:
            raise ValueError(
                "Facets require at least one group and a positive col_wrap."
            )
        ncols = min(col_wrap, len(groups))
        nrows = ceil(len(groups) / ncols)
        self.fig.clear()
        self.fig.set_layout_engine("constrained")
        axes = self.fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
        for ax, (name, group) in zip(axes.flat, groups):
            self.ax = ax
            sample_count = group[rank_col].isin(range(n_members + 1)).sum()
            self.plot(
                group,
                rank_col=rank_col,
                n_members=n_members,
                normalize=normalize,
                title=f"{name} · n={sample_count:,}",
                **options,
            )
            ax.get_legend().remove()
            ax.label_outer()
        for ax in list(axes.flat)[len(groups) :]:
            ax.set_visible(False)
        self.ax = axes.flat[0]
        heading = title or f"Ensemble rank histograms · {n_members} members"
        self.fig.suptitle(heading + "\nDashed line: expected uniform ranks")


# TDD Anchors:
# 1. test_flat_distribution: Verify perfectly uniform ranks yield flat line.
# 2. test_normalization: Check sum of frequencies is 1.0.
# 3. test_missing_ranks: Ensure ranks with 0 counts are plotted as 0.
