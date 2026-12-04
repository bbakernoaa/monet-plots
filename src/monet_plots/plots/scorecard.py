from typing import Any, Optional

import matplotlib as mpl
import numpy as np
import pandas as pd

from ..plot_utils import to_dataframe, validate_dataframe
from ..style import FIGURE_STYLES
from ._heatmap import draw_heatmap
from .base import BasePlot, figure_style


def _rc_fontsize(key: str) -> float:
    """Read an rcParams font size as points, accepting named sizes.

    Styles may set e.g. ``legend.fontsize='medium'``; ``float()`` on that
    raises. FontProperties resolves named sizes to points.
    """
    value = mpl.rcParams[key]
    try:
        return float(value)
    except (TypeError, ValueError):
        from matplotlib.font_manager import FontProperties

        return float(FontProperties(size=value).get_size_in_points())


class ScorecardPlot(BasePlot):
    """
    Scorecard Plot.

    Heatmap table displaying performance metrics across multiple dimensions
    (e.g., Variables vs Lead Times), colored by performance relative to a baseline.

    Functional Requirements:
    1. Heatmap grid: Rows (Variables/Regions), Cols (Lead Times/Levels).
    2. Color cells based on statistic (e.g., Difference from Baseline, RMSE ratio).
    3. Annotate cells with symbols (+/-) or values indicating significance.
    4. Label the direction of improvement when provided.

    Edge Cases:
    - Missing data for some cells (show as white/gray).
    - Infinite values (clip or mask).
    """

    _grouped_by_default = False

    def __init__(self, fig=None, ax=None, **kwargs):
        if fig is None and ax is None and kwargs.get("style") in FIGURE_STYLES:
            kwargs.setdefault("layout", "constrained")
        super().__init__(fig=fig, ax=ax, **kwargs)

    @figure_style
    def plot(
        self,
        data: Any,
        x_col: str,
        y_col: str,
        val_col: str,
        sig_col: Optional[str] = None,
        cmap: str = "RdBu_r",
        center: float = 0.0,
        annot_cols: Optional[list[str]] = None,
        cbar_labels: Optional[tuple[str, str]] = None,
        key_text: Optional[str] = None,
        *,
        row_group: str | None = None,
        col_group: str | None = None,
        row_groups: list[str] | None = None,
        col_groups: list[str] | None = None,
        baseline: str | None = None,
        units: str | None = None,
        lower_is_better: bool | None = None,
        effect_col: str | None = None,
        lower_col: str | None = None,
        upper_col: str | None = None,
        status_col: str | None = None,
        sig_strength_col: str | None = None,
        show_significance: bool = True,
        confidence_level: float | None = None,
        metviewer_style: bool = False,
        subtitle: str | None = None,
        date_range: str | None = None,
        **kwargs,
    ):
        """
        Main plotting method.

        Args:
            data (pd.DataFrame, np.ndarray, xr.Dataset, xr.DataArray): Long-format dataframe.
            x_col (str): Column for x-axis (Columns).
            y_col (str): Column for y-axis (Rows).
            val_col (str): Column for cell values (color).
            sig_col (str, optional): Column for significance (marker).
            cmap (str): Colormap.
            center (float): Center value for colormap divergence.
            annot_cols (list[str], optional): Columns to combine for cell annotations (e.g., ['mod', 'obs']).
            cbar_labels (tuple[str, str], optional): Labels for the left and right ends of the colorbar.
            key_text (str, optional): Text to display in a legend box at the top right.
            row_group: Optional column grouping rows, shown with block dividers.
            col_group: Optional column grouping columns under a second header.
            baseline: Name of the reference for precomputed differences.
            units: Units of the cell values and color scale.
            lower_is_better: Set the interpretation of negative and positive changes.
            **kwargs: Heatmap options such as annot, fmt, mask, and cbar_kws.
        """
        df = to_dataframe(data).copy()
        validate_dataframe(df, required_columns=[x_col, y_col, val_col])
        df[val_col] = df[val_col].to_numpy(dtype=float, na_value=np.nan)

        comparison_cols = (effect_col, lower_col, upper_col, status_col)
        if sig_strength_col:
            validate_dataframe(df, required_columns=[sig_strength_col])
        if any(comparison_cols) and not all(comparison_cols):
            raise ValueError(
                "effect_col, lower_col, upper_col, and status_col must be provided together"
            )
        if all(comparison_cols):
            validate_dataframe(df, required_columns=list(comparison_cols))
            try:
                for column in (effect_col, lower_col, upper_col):
                    df[column] = pd.to_numeric(df[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "effect_col, lower_col, and upper_col must contain numeric values"
                ) from exc
            low_values = df[lower_col].to_numpy(dtype=float, na_value=np.nan)
            high_values = df[upper_col].to_numpy(dtype=float, na_value=np.nan)
            finite_bounds = np.isfinite(low_values) & np.isfinite(high_values)
            invalid_order = finite_bounds & (low_values > high_values)
            if invalid_order.any():
                raise ValueError("lower_col values must not exceed upper_col values")
        if confidence_level is not None and not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if confidence_level is not None and not all(comparison_cols):
            raise ValueError("confidence_level requires comparison columns")

        # Extract title before passing kwargs to heatmap
        title = kwargs.pop("title", "" if metviewer_style else "Performance Scorecard")

        if (row_group is not None and row_groups is not None) or (
            col_group is not None and col_groups is not None
        ):
            raise ValueError("Cannot combine legacy and new group arguments")
        nested = row_groups is not None or col_groups is not None
        if nested:
            row_group = (
                row_groups
                if row_groups is not None
                else ([row_group] if row_group else [])
            )
            col_group = (
                col_groups
                if col_groups is not None
                else ([col_group] if col_group else [])
            )

        grouped_layout = (
            self._grouped_by_default
            or self._figure_style is not None
            or metviewer_style
            or any(
                value is not None
                for value in (
                    row_group,
                    col_group,
                    baseline,
                    units,
                    lower_is_better,
                    row_groups,
                    col_groups,
                    effect_col,
                )
            )
        )
        if grouped_layout:
            self._plot_grouped(
                df,
                x_col,
                y_col,
                val_col,
                sig_col,
                annot_cols,
                row_group,
                col_group,
                baseline,
                units,
                lower_is_better,
                title,
                cmap,
                center,
                cbar_labels,
                key_text,
                kwargs
                | {
                    "_comparison_cols": comparison_cols
                    if all(comparison_cols)
                    else None,
                    "_sig_strength_col": sig_strength_col,
                    "_show_significance": show_significance,
                    "_confidence_level": confidence_level,
                    "_metviewer_style": metviewer_style,
                    "_subtitle": subtitle,
                    "_date_range": date_range,
                },
            )
            return

        # Pivot Data
        pivot_data = df.pivot(index=y_col, columns=x_col, values=val_col)

        # Handle annotations
        if annot_cols:
            validate_dataframe(df, required_columns=annot_cols)
            # Create a combined annotation column
            df["_combined_annot"] = df[annot_cols[0]].map(
                lambda x: f"{x:.1f}" if pd.notna(x) else ""
            )
            for col in annot_cols[1:]:
                df["_combined_annot"] += " | " + df[col].map(
                    lambda x: f"{x:.1f}" if pd.notna(x) else ""
                )
            annot_data = df.pivot(index=y_col, columns=x_col, values="_combined_annot")
            kwargs["annot"] = annot_data
            kwargs["fmt"] = ""
        else:
            kwargs.setdefault("annot", True)
            kwargs.setdefault("fmt", ".2f")

        # Layout adjustments for WeatherMesh look
        cbar_ax = None
        is_weathermesh_layout = bool(cbar_labels or key_text)

        if is_weathermesh_layout:
            self.ax.set_title(title, pad=60)

            if cbar_labels:
                # Create a small axes for the colorbar at the top left
                cbar_ax = self.fig.add_axes([0.15, 0.85, 0.3, 0.02])
                kwargs["cbar_ax"] = cbar_ax
                kwargs["cbar_kws"] = kwargs.get("cbar_kws", {})
                kwargs["cbar_kws"]["orientation"] = "horizontal"

            if key_text:
                # Add a box at the top right
                self.fig.text(
                    0.85,
                    0.86,
                    key_text,
                    ha="right",
                    va="center",
                    bbox=dict(boxstyle="square", facecolor="white", edgecolor="black"),
                )
        else:
            self.ax.set_title(title)

        # Plot Heatmap
        kwargs.setdefault("linewidths", 0.5)
        kwargs.setdefault("linecolor", "lightgray")
        draw_heatmap(
            self.ax,
            pivot_data.to_numpy(),
            xlabels=pivot_data.columns,
            ylabels=pivot_data.index,
            cmap=cmap,
            center=center,
            **kwargs,
        )

        # Post-process colorbar labels
        if cbar_ax and cbar_labels:
            cbar_ax.set_xticks([])
            cbar_ax.set_yticks([])
            self.fig.text(0.15, 0.83, cbar_labels[0], ha="left", va="top", fontsize=9)
            self.fig.text(0.45, 0.83, cbar_labels[1], ha="right", va="top", fontsize=9)

        # Add Significance Markers
        if sig_col:
            pivot_sig = df.pivot(index=y_col, columns=x_col, values=sig_col)
            self._overlay_significance(pivot_data, pivot_sig)

        self.ax.set_xlabel(x_col.title())
        if is_weathermesh_layout:
            self.ax.set_ylabel("")
            self.ax.tick_params(axis="x", rotation=0)
        else:
            self.ax.set_ylabel(y_col.title())
            self.ax.tick_params(axis="x", rotation=45)

        # Invert Y axis to have cities A-Z from top to bottom if desired,
        # but pivot might have already sorted them.

    def _plot_grouped(
        self,
        df,
        x_col,
        y_col,
        val_col,
        sig_col,
        annot_cols,
        row_group,
        col_group,
        baseline,
        units,
        lower_is_better,
        title,
        cmap,
        center,
        cbar_labels,
        key_text,
        options,
    ):
        comparison_cols = options.pop("_comparison_cols", None)
        sig_strength_col = options.pop("_sig_strength_col", None)
        show_significance = options.pop("_show_significance", True)
        confidence_level = options.pop("_confidence_level", None)
        metviewer_style = options.pop("_metviewer_style", False)
        subtitle = options.pop("_subtitle", None)
        date_range = options.pop("_date_range", None)
        row_keys = (
            row_group
            if isinstance(row_group, list)
            else [row_group]
            if row_group
            else []
        ) + [y_col]
        col_keys = (
            col_group
            if isinstance(col_group, list)
            else [col_group]
            if col_group
            else []
        ) + [x_col]
        validate_dataframe(
            df,
            required_columns=row_keys
            + col_keys
            + (annot_cols or [])
            + ([sig_col] if sig_col else []),
        )

        def ordered_index(keys):
            unique = df[keys].drop_duplicates()
            if len(keys) == 1:
                return pd.Index(unique[keys[0]])
            paths = unique[keys].itertuples(index=False, name=None)
            tree = {}
            for path in paths:
                node = tree
                for value in path:
                    node = node.setdefault(value, {})

            def flatten(node, prefix=()):
                if not node:
                    yield prefix
                for value, child in node.items():
                    yield from flatten(child, prefix + (value,))

            return pd.MultiIndex.from_tuples(list(flatten(tree)), names=keys)

        rows, columns = ordered_index(row_keys), ordered_index(col_keys)

        def grid(column):
            return df.pivot(index=row_keys, columns=col_keys, values=column).reindex(
                index=rows, columns=columns
            )

        values = grid(val_col).replace([np.inf, -np.inf], np.nan)
        raw = values.to_numpy(dtype=float, na_value=np.nan)
        if metviewer_style:
            if not comparison_cols:
                raise ValueError("metviewer_style requires comparison columns")
            self._render_metviewer_table(
                rows=rows,
                columns=columns,
                row_keys=row_keys,
                col_keys=col_keys,
                raw=raw,
                grid=grid,
                comparison_cols=comparison_cols,
                sig_strength_col=sig_strength_col,
                title=title,
                subtitle=subtitle,
                date_range=date_range,
                confidence_level=confidence_level,
                show_values=options.pop("annot", False),
                show_significance=show_significance,
            )
            return
        finite = raw[np.isfinite(raw)]
        span = np.max(np.abs(finite - center)) if finite.size else 0
        low = options.pop("vmin", None)
        high = options.pop("vmax", None)
        span = (
            float(
                max(
                    span,
                    abs(low - center) if low is not None else 0,
                    abs(high - center) if high is not None else 0,
                )
            )
            or 1.0
        )
        norm = options.pop("norm", None)
        if norm is None:
            norm = mpl.colors.TwoSlopeNorm(
                vmin=center - span if low is None else low,
                vcenter=center,
                vmax=center + span if high is None else high,
            )
        else:
            if norm.vmin is None and low is not None:
                norm.vmin = low
            if norm.vmax is None and high is not None:
                norm.vmax = high
            norm.autoscale_None(
                finite if finite.size else [center - span, center + span]
            )

        cell_format = options.pop("fmt", "+.1f")
        annotations = options.pop("annot", True)
        generated_annotations = annotations is True
        flags = (
            grid(sig_col).eq(True).fillna(False).to_numpy(dtype=bool) & np.isfinite(raw)
            if sig_col
            else None
        )
        if generated_annotations:
            if annot_cols:
                columns_to_show = [grid(column).to_numpy() for column in annot_cols]
                annotations = np.array(
                    [
                        " | ".join(
                            f"{column[i, j]:.1f}" if pd.notna(column[i, j]) else "—"
                            for column in columns_to_show
                        )
                        for i, j in np.ndindex(raw.shape)
                    ],
                    dtype=object,
                ).reshape(raw.shape)
            else:
                annotations = np.array(
                    [
                        format(value, cell_format).replace("-", "−")
                        for value in raw.flat
                    ],
                    dtype=object,
                ).reshape(raw.shape)
            if flags is not None:
                annotations[flags] = [text + "*" for text in annotations[flags]]
            cell_format = ""

        scale_label = f"Difference vs {baseline}" if baseline else val_col
        if units:
            scale_label += f" ({units})"
        if lower_is_better is not None:
            left, right = (
                ("better", "worse") if lower_is_better else ("worse", "better")
            )
            scale_label += f"  ·  Left: {left}  |  Right: {right}"
        under, over = np.any(finite < norm.vmin), np.any(finite > norm.vmax)
        extend = (
            "both"
            if under and over
            else "min"
            if under
            else "max"
            if over
            else "neither"
        )
        cbar = {
            "orientation": "horizontal",
            "pad": 0.09,
            "extend": extend,
            "label": scale_label,
            **options.pop("cbar_kws", {}),
        }
        options.setdefault("linewidths", 0.7)
        options.setdefault("linecolor", "white")
        palette = mpl.colormaps.get_cmap(cmap).with_extremes(bad="#e6e9ee")
        mesh = draw_heatmap(
            self.ax,
            raw,
            cmap=palette,
            norm=norm,
            annot=annotations,
            fmt=cell_format,
            cbar_kws=cbar,
            **options,
        )

        colorbar = mesh.colorbar
        if cbar_labels and colorbar is not None:
            colorbar_ax = colorbar.ax
            if colorbar.orientation == "horizontal":
                for x, label, align in zip(
                    (0, 1), cbar_labels, ("left", "right"), strict=True
                ):
                    colorbar_ax.text(
                        x,
                        1.1,
                        label,
                        ha=align,
                        va="bottom",
                        transform=colorbar_ax.transAxes,
                    )
            else:
                for y, label in zip((0, 1), cbar_labels, strict=True):
                    colorbar_ax.text(
                        1.1,
                        y,
                        label,
                        ha="left",
                        va="center",
                        transform=colorbar_ax.transAxes,
                    )
        if flags is not None and not generated_annotations:
            for i, j in zip(*np.where(flags), strict=True):
                lightness = np.dot(
                    palette(norm(raw[i, j]))[:3], [0.2126, 0.7152, 0.0722]
                )
                corner = annotations is not False
                self.ax.text(
                    j + (0.85 if corner else 0.5),
                    i + (0.2 if corner else 0.5),
                    "*",
                    ha="center",
                    va="center",
                    fontweight="bold",
                    color="black" if lightness > 0.5 else "white",
                )

        if comparison_cols:
            effect, lower, upper, status = (
                grid(column).to_numpy() for column in comparison_cols
            )
            strength = (
                grid(sig_strength_col).to_numpy(dtype=float, na_value=np.nan)
                if sig_strength_col
                else np.full(raw.shape, np.nan)
            )
            for i, j in np.ndindex(raw.shape) if show_significance else ():
                if not np.isfinite(raw[i, j]):
                    continue
                usable = (
                    not pd.isna(status[i, j])
                    and status[i, j] == "available"
                    and all(
                        pd.notna(v) and np.isfinite(v)
                        for v in (effect[i, j], lower[i, j], upper[i, j])
                    )
                    and lower[i, j] <= upper[i, j]
                )
                significant = usable and (upper[i, j] < 0 or lower[i, j] > 0)
                if not usable or not significant or not np.isfinite(strength[i, j]):
                    self.ax.add_patch(
                        mpl.patches.Rectangle(
                            (j, i),
                            1,
                            1,
                            facecolor="#bdbdbd",
                            edgecolor="black",
                            linewidth=0.45,
                            zorder=4,
                        )
                    )
                    if not usable or (significant and not np.isfinite(strength[i, j])):
                        self.ax.text(
                            j + 0.5,
                            i + 0.5,
                            "?",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="#526171",
                            zorder=6,
                        )
                    continue
                strength_value = float(np.clip(strength[i, j], 0, 1))
                size = 5 if strength_value < 0.95 else 7 if strength_value < 0.99 else 9
                symbol = "▲" if upper[i, j] < 0 else "▼"
                self.ax.text(
                    j + 0.5,
                    i + 0.5,
                    symbol,
                    ha="center",
                    va="center",
                    fontsize=size,
                    color="#078b35" if symbol == "▲" else "#c71920",
                    zorder=6,
                )
            if show_significance:
                confidence_note = (
                    f"{confidence_level:.0%} CI; "
                    if confidence_level is not None
                    else ""
                )
                self.ax.text(
                    1,
                    -0.12,
                    f"{confidence_note}arrow size: increasing bootstrap support   Gray: not significant / unavailable",
                    transform=self.ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=8,
                    clip_on=False,
                )

        if annotations is not False:
            for i, j in zip(*np.where(~np.isfinite(raw)), strict=True):
                self.ax.text(
                    j + 0.5, i + 0.5, "—", ha="center", va="center", color="#526171"
                )
        self.ax.set_xticks(
            np.arange(len(columns)) + 0.5, columns.get_level_values(-1), rotation=0
        )
        row_labels = rows.get_level_values(-1).astype(str).tolist()
        if row_group and not isinstance(row_group, list):
            group_values = rows.get_level_values(0)
            starts = np.r_[0, np.flatnonzero(group_values[1:] != group_values[:-1]) + 1]
            for start in starts:
                row_labels[start] = f"{group_values[start]}  /  {row_labels[start]}"
                if start:
                    self.ax.axhline(start, color="#455467", linewidth=1.3)
        self.ax.set_yticks(np.arange(len(rows)) + 0.5, row_labels, rotation=0)
        self.ax.tick_params(axis="both", length=0)
        self.ax.xaxis.tick_top()
        if col_group and not isinstance(col_group, list):
            group_values = columns.get_level_values(0)
            bounds = np.r_[
                0,
                np.flatnonzero(group_values[1:] != group_values[:-1]) + 1,
                len(columns),
            ]
            header = self.ax.secondary_xaxis("top")
            header.set_xticks((bounds[:-1] + bounds[1:]) / 2, group_values[bounds[:-1]])
            header.tick_params(length=0, pad=15)
            header.spines["top"].set_visible(False)
            for label in header.get_xticklabels():
                label.set_fontweight("bold")
            for boundary in bounds[1:-1]:
                self.ax.axvline(boundary, color="#455467", linewidth=1.3)
        if isinstance(row_group, list):
            # One gutter per OUTER header level, laid out in figure coordinates
            # so the gutters cannot collide with the innermost level's tick
            # labels (which matplotlib already reserves room for). The previous
            # single fixed offset put the group name on top of the tick label
            # and rendered "rmsed2m (K)".
            level_keys = [*row_group, y_col]
            full_paths = [tuple(v) for v in rows.tolist()]
            outer_levels = max(0, len(level_keys) - 1)
            if outer_levels:
                max_lengths = [
                    max((len(str(path[depth])) for path in full_paths), default=1)
                    for depth in range(outer_levels)
                ]
                # Rough figure-fraction cost per character at tick-label size.
                char_fraction = 0.0072
                widths = [
                    min(0.20, 0.015 + char_fraction * length) for length in max_lengths
                ]
                bbox = self.ax.get_position()
                gap = 0.006
                left_needed = sum(widths) + gap + 0.012
                if bbox.x0 < left_needed:
                    # Widen the left margin rather than drawing text off-canvas;
                    # savefig() does not use a tight bounding box.
                    self.ax.set_position(
                        [left_needed, bbox.y0, bbox.x1 - left_needed, bbox.height]
                    )
                    bbox = self.ax.get_position()
                trans = mpl.transforms.blended_transform_factory(
                    self.fig.transFigure, self.ax.transAxes
                )
                x_pos = bbox.x0 - gap
                row_count = max(1, len(rows))
                for depth in reversed(range(outer_levels)):
                    x_pos -= widths[depth]
                    paths = [path[: depth + 1] for path in full_paths]
                    starts = [0] + [
                        i for i in range(1, len(paths)) if paths[i] != paths[i - 1]
                    ]
                    ends = starts[1:] + [len(paths)]
                    for start, end in zip(starts, ends, strict=True):
                        self.ax.text(
                            x_pos + widths[depth] / 2,
                            1.0 - (start + end) / (2 * row_count),
                            str(paths[start][-1]),
                            transform=trans,
                            ha="center",
                            va="center",
                            clip_on=False,
                            fontsize=_rc_fontsize("ytick.labelsize"),
                        )
                    if starts and depth:
                        for boundary in starts[1:]:
                            self.ax.axhline(boundary, color="#455467", linewidth=1.0)
        if isinstance(col_group, list):
            for level in range(len(col_group)):
                paths = [tuple(v[: level + 1]) for v in columns.tolist()]
                starts = [0] + [
                    i for i in range(1, len(paths)) if paths[i] != paths[i - 1]
                ]
                ends = starts[1:] + [len(paths)]
                for start, end in zip(starts, ends, strict=True):
                    self.ax.text(
                        (start + end) / 2,
                        1.05 + 0.08 * (len(col_group) - level - 1),
                        str(paths[start][-1]),
                        transform=self.ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        clip_on=False,
                    )
                    if start:
                        self.ax.axvline(start, color="#455467", linewidth=1.0)
        self.ax.set(xlabel="", ylabel="")
        heading = f"{title}\nRelative to {baseline}" if baseline else title
        if sig_col:
            heading += "  ·  * Significant"
        title_pad = 39 if col_group else 24
        if key_text:
            self.ax.annotate(
                key_text,
                xy=(1, 1),
                xycoords="axes fraction",
                xytext=(0, title_pad),
                textcoords="offset points",
                ha="right",
                va="bottom",
                annotation_clip=False,
                bbox={"facecolor": "white", "edgecolor": "#455467"},
            )
            title_pad += 16
        self.ax.set_title(heading, loc="left", pad=title_pad, fontweight="bold")

    def _render_metviewer_table(
        self,
        *,
        rows,
        columns,
        row_keys,
        col_keys,
        raw,
        grid,
        comparison_cols,
        sig_strength_col,
        title,
        subtitle,
        date_range,
        confidence_level,
        show_values,
        show_significance,
    ):
        """Render a MONET-styled scorecard with METviewer table and significance conventions."""
        axes = self.ax
        figure = self.fig
        figure.set_layout_engine("none")
        axes.clear()
        row_paths = (
            list(rows.tolist())
            if isinstance(rows, pd.MultiIndex)
            else [(value,) for value in rows.tolist()]
        )
        col_paths = (
            list(columns.tolist())
            if isinstance(columns, pd.MultiIndex)
            else [(value,) for value in columns.tolist()]
        )
        row_widths = []
        for level in range(len(row_keys)):
            max_label_length = max(len(str(path[level])) for path in row_paths)
            row_widths.append(max(1.0, min(3.0, 0.24 * max_label_length)))
        row_offsets = np.cumsum([0.0] + row_widths[:-1]).tolist()
        left_columns = sum(row_widths)
        figure.set_size_inches(
            max(7.5, 0.32 * (left_columns + len(columns))),
            # Height follows the row count: a 3-row pair-difference table must
            # not be stretched to a page-tall grid, while long tables still grow.
            max(5.0, 0.35 * (len(rows) + len(col_keys)) + 3.0),
            forward=True,
        )
        axes.set_position([0.035, 0.18, 0.93, 0.74])
        axes.set_xlim(0, left_columns + len(columns))
        axes.set_ylim(len(col_keys) + len(rows), 0)
        axes.axis("off")

        # Preserve the active MONET-plots / Matplotlib theme for typography and
        # title treatment while the cell grid keeps its METviewer-specific fills.
        text_color = mpl.rcParams["text.color"]
        title_color = mpl.rcParams["axes.titlecolor"]
        if title_color == "auto":
            title_color = text_color
        title_size = mpl.rcParams["axes.titlesize"]
        title_weight = mpl.rcParams["axes.titleweight"]
        title_location = mpl.rcParams["axes.titlelocation"]
        title_x = {"left": 0.035, "center": 0.5, "right": 0.965}[title_location]
        body_size = mpl.rcParams["font.size"]
        # Metadata lines step by their own rendered height, not a fixed figure
        # fraction: on a short (few-row) figure a fixed 0.025 step is smaller
        # than the title's line height and the lines collide.
        figure_height = float(figure.get_size_inches()[1])
        title_step = max(0.025, (title_size * 1.45 / 72.0) / figure_height)
        body_step = max(0.021, (body_size * 1.45 / 72.0) / figure_height)
        metadata_y = 0.985
        if title:
            figure.text(
                title_x,
                metadata_y,
                title,
                color=title_color,
                ha=title_location,
                va="top",
                fontsize=title_size,
                fontweight=title_weight,
            )
            metadata_y -= title_step
        if subtitle:
            figure.text(
                title_x,
                metadata_y,
                subtitle,
                color=text_color,
                ha=title_location,
                va="top",
                fontsize=body_size,
            )
            metadata_y -= body_step
        if date_range:
            figure.text(
                title_x,
                metadata_y,
                date_range,
                color=text_color,
                ha=title_location,
                va="top",
                fontsize=body_size,
            )

        header_rows = len(col_keys)

        def draw_cell(x, y, width=1, height=1, fill="#FFFFFF"):
            axes.add_patch(
                mpl.patches.Rectangle(
                    (x, y),
                    width,
                    height,
                    facecolor=fill,
                    edgecolor="#000000",
                    linewidth=0.55,
                    zorder=1,
                )
            )

        for y in range(header_rows):
            for x, width in zip(row_offsets, row_widths, strict=True):
                draw_cell(x, y, width=width)

        # Column labels merge cells sharing each complete parent prefix.
        for level in range(header_rows):
            start = 0
            while start < len(col_paths):
                prefix = col_paths[start][: level + 1]
                end = start + 1
                while end < len(col_paths) and col_paths[end][: level + 1] == prefix:
                    end += 1
                draw_cell(left_columns + start, level, end - start)
                axes.text(
                    left_columns + (start + end) / 2,
                    level + 0.5,
                    str(col_paths[start][level]),
                    color=text_color,
                    ha="center",
                    va="center",
                    fontsize=min(8.0, _rc_fontsize("axes.labelsize"))
                    if level == 0
                    else min(5.5, _rc_fontsize("xtick.labelsize")),
                    zorder=2,
                )
                start = end

        # Row labels merge by parent prefix and occupy actual bordered cells.
        for level in range(len(row_keys)):
            start = 0
            while start < len(row_paths):
                prefix = row_paths[start][: level + 1]
                end = start + 1
                while end < len(row_paths) and row_paths[end][: level + 1] == prefix:
                    end += 1
                draw_cell(
                    row_offsets[level],
                    header_rows + start,
                    width=row_widths[level],
                    height=end - start,
                )
                axes.text(
                    row_offsets[level] + row_widths[level] / 2,
                    header_rows + (start + end) / 2,
                    str(row_paths[start][level]),
                    color=text_color,
                    ha="center",
                    va="center",
                    fontsize=min(7.0, _rc_fontsize("ytick.labelsize")),
                    zorder=2,
                )
                start = end

        effect, lower, upper, status = (
            grid(column).to_numpy() for column in comparison_cols
        )
        strength = (
            grid(sig_strength_col).to_numpy(dtype=float, na_value=np.nan)
            if sig_strength_col
            else np.full(raw.shape, np.nan)
        )
        gray, green, pink, white = "#BDBDBD", "#A9F5A9", "#F5A9BC", "#FFFFFF"

        for row, column in np.ndindex(raw.shape):
            x, y = left_columns + column, header_rows + row
            value = raw[row, column]
            if not np.isfinite(value):
                draw_cell(x, y, fill=white)
                continue
            valid = (
                pd.notna(status[row, column])
                and status[row, column] == "available"
                and all(
                    pd.notna(item) and np.isfinite(item)
                    for item in (
                        effect[row, column],
                        lower[row, column],
                        upper[row, column],
                    )
                )
                and lower[row, column] <= upper[row, column]
            )
            improves = valid and upper[row, column] < 0
            degrades = valid and lower[row, column] > 0
            strength_value = (
                float(np.clip(strength[row, column], 0, 1))
                if np.isfinite(strength[row, column])
                else np.nan
            )
            fill, symbol, color = gray, "", "#000000"
            if show_significance and (
                not valid
                or ((improves or degrades) and not np.isfinite(strength_value))
            ):
                # Missing interval or strength is unknown, not evidence of no significance.
                fill, symbol, color = white, "?", "#526171"
            elif show_significance and (improves or degrades):
                if strength_value >= 0.999:
                    fill = white
                    symbol = "▲" if improves else "▼"
                    color = "#009120" if improves else "#FF0000"
                elif strength_value >= 0.99:
                    fill = white
                    symbol = "▴" if improves else "▾"
                    color = "#009120" if improves else "#FF0000"
                elif strength_value >= 0.95:
                    fill = green if improves else pink
            elif not show_significance:
                fill = white

            draw_cell(x, y, fill=fill)
            if symbol:
                axes.text(
                    x + 0.5,
                    y + 0.5,
                    symbol,
                    color=color,
                    ha="center",
                    va="center",
                    fontsize=10 if symbol in {"▲", "▼"} else 7,
                    zorder=2,
                )
            if show_values is True and np.isfinite(value):
                # Precision follows magnitude so a 4-digit pressure score fits
                # its cell instead of overflowing into the neighbours.
                magnitude = abs(value)
                if magnitude >= 1000:
                    label = f"{value:.0f}"
                elif magnitude >= 100:
                    label = f"{value:.1f}"
                else:
                    label = f"{value:.2f}"
                axes.text(
                    x + 0.5,
                    y + (0.78 if symbol else 0.5),
                    label,
                    color="#111111",
                    ha="center",
                    va="center",
                    fontsize=6 if len(label) <= 6 else 5,
                    zorder=3,
                )

        legend_size = min(10.0, max(8.5, _rc_fontsize("legend.fontsize")))
        # Matplotlib fills multi-column legends column-first. Interleave the
        # handles so the displayed rows read left-to-right by outcome.
        legend_handles = [
            mpl.patches.Patch(facecolor=green, edgecolor="#000000"),
            mpl.patches.Patch(facecolor=pink, edgecolor="#000000"),
            mpl.lines.Line2D(
                [], [], linestyle="none", marker="^", markersize=5, color="#009120"
            ),
            mpl.lines.Line2D(
                [], [], linestyle="none", marker="v", markersize=5, color="#FF0000"
            ),
            mpl.lines.Line2D(
                [], [], linestyle="none", marker="^", markersize=9, color="#009120"
            ),
            mpl.lines.Line2D(
                [], [], linestyle="none", marker="v", markersize=9, color="#FF0000"
            ),
            mpl.patches.Patch(facecolor=gray, edgecolor="#000000"),
            mpl.lines.Line2D(
                [], [], linestyle="none", marker="$?$", markersize=9, color="#526171"
            ),
        ]
        legend_labels = [
            "95% better",
            "95% worse",
            "99% better",
            "99% worse",
            "99.9% better",
            "99.9% worse",
            "No significant difference",
            "Unavailable (?)",
        ]
        figure.legend(
            legend_handles,
            legend_labels,
            title="Significance",
            loc="lower center",
            bbox_to_anchor=(0.5, 0.045),
            ncol=4,
            frameon=False,
            fontsize=legend_size,
            title_fontsize=legend_size + 1,
            handlelength=1.0,
            handletextpad=0.45,
            columnspacing=1.15,
            labelspacing=0.75,
            borderaxespad=0,
        )
        figure.text(
            0.5,
            0.012,
            (
                f"{confidence_level:.0%} bootstrap interval; cell fills: 95%, small triangles: 99%, large triangles: 99.9%"
                if confidence_level is not None
                else "Bootstrap significance: cell fills 95%, small triangles: 99%, large triangles: 99.9%"
            ),
            ha="center",
            va="bottom",
            fontsize=min(7.0, _rc_fontsize("font.size")),
            color=text_color,
        )

    def _overlay_significance(self, data_grid, sig_grid):
        """
        Overlays markers for significant differences.

        Assumes sig_grid contains boolean or truthy values for significance.
        """
        rows, cols = data_grid.shape
        for i in range(rows):
            for j in range(cols):
                sig_val = sig_grid.iloc[i, j]
                if pd.notna(sig_val) and bool(sig_val):
                    # Position at center of cell
                    self.ax.text(
                        j + 0.5,
                        i + 0.5,
                        "*",
                        ha="center",
                        va="center",
                        fontweight="bold",
                        fontsize=12,
                        color="black",
                        zorder=5,
                    )


# TDD Anchors:
# 1. test_pivot_logic: Verify long-to-wide conversion.
# 2. test_significance_overlay: Verify markers are placed only on significant cells.
