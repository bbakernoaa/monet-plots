"""Long-frame helpers for verification scorecards.

Scorecard renderers consume a *long* frame: one row per (group..., statistic)
cell with the score plus any annotations. Callers arrive with their own nesting
(per-task dictionaries, per-model results, bootstrap uncertainty tables), so the
translation into that frame — and the layout decision of which columns become
axes versus header bands — lives here rather than in every downstream workflow.

Nothing in this module computes statistics or draws figures; it only reshapes
and classifies.

Layout vocabulary
-----------------
``x_col`` / ``y_col``
    The two axis columns of the grid.
``row_groups`` / ``col_groups``
    Optional lists of *outer* header bands, ordered outermost first. The axis
    column is always the innermost level of its side.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable, List, Mapping, Optional, Sequence

import pandas as pd

logger = logging.getLogger(__name__)

#: Columns that carry one scalar per cell rather than a grouping key.
_VALUE_COLUMNS = ("value", "n", "effect", "lower", "upper", "significance_strength")

#: Columns that are metadata about the comparison, not a tier worth grouping on
#: unless the caller explicitly asks for them.
_CONTEXT_COLUMNS = ("reference",)


def infer_scorecard_axes(
    frame: pd.DataFrame,
    *,
    x: Optional[str] = None,
    y: Optional[str] = None,
    row_groups: Optional[Iterable[str]] = None,
    col_groups: Optional[Iterable[str]] = None,
    require_model_tier: bool = False,
    lead_day_column: str = "lead_day",
) -> tuple[str, str, List[str], List[str]]:
    """Resolve axes and header bands for a scorecard frame.

    A caller usually names the axis it cares about and leaves the rest to the
    data: a "RMSE by region" figure says ``x="region"`` and lets the statistic
    become a row band. This function fills in everything unnamed, using only
    tiers the frame actually varies over.

    Parameters
    ----------
    frame
        Long-format scorecard data.
    x, y
        Explicit axis columns. Anything given always wins.
    row_groups, col_groups
        Explicit outer bands. Anything given always wins and is never moved.
    require_model_tier
        Give models their own row band when more than one model is present.
        Needed when several models are compared against one reference: they
        otherwise collide in the same cell and the grid cannot be pivoted.
    lead_day_column
        Name of the forecast-day column; used only for the default axis order.

    Returns
    -------
    tuple
        ``(x_col, y_col, row_groups, col_groups)``. Bands are lists ordered
        outermost first and are disjoint from the axes.
    """
    available = [str(column) for column in frame.columns]

    def varies(column: str) -> bool:
        return column in available and frame[column].nunique(dropna=True) > 1

    rows = [str(group) for group in (row_groups or []) if str(group) in available]
    cols = [str(group) for group in (col_groups or []) if str(group) in available]

    resolved_y = y if y in available else "variable"
    resolved_x = x if x in available else None

    # The statistic is the defining row band of a verification scorecard: it
    # carries the unit information. Add it unless an axis already exposes it.
    if (
        varies("metric")
        and "metric" not in rows
        and resolved_y != "metric"
        and resolved_x != "metric"
    ):
        rows = ["metric", *rows]

    if resolved_x is None:
        # Widest-to-narrowest, skipping anything already used as an axis or band.
        for candidate in (lead_day_column, "region", "model", "variable"):
            if candidate != resolved_y and candidate not in cols and varies(candidate):
                resolved_x = candidate
                break
        else:
            resolved_x = (
                "region"
                if "region" in available and resolved_y != "region"
                else resolved_y
            )

    if resolved_x == resolved_y:
        # The axes must differ; move the row axis to the next useful tier.
        for candidate in ("variable", "region", "model", lead_day_column, "metric"):
            if candidate != resolved_x and candidate in available:
                resolved_y = candidate
                break

    # A band that duplicates an axis would split the grid twice over.
    rows = [group for group in rows if group not in (resolved_x, resolved_y)]
    cols = [group for group in cols if group not in (resolved_x, resolved_y)]

    if (
        require_model_tier
        and varies("model")
        and resolved_x != "model"
        and resolved_y != "model"
        and "model" not in rows
        and "model" not in cols
    ):
        rows = ["model", *rows]

    if (
        varies("region")
        and resolved_x != "region"
        and resolved_y != "region"
        and "region" not in cols
    ):
        cols = [*cols, "region"]

    # Every varying tier must be an axis or a band. A tier that is neither is
    # invisible to the layout, so several rows collapse onto one cell and the
    # grid cannot be pivoted ("Index contains duplicate entries"). Fold any
    # leftover tier into the columns, innermost, rather than dropping samples.
    accounted = {resolved_x, resolved_y, *rows, *cols}
    for candidate in grouping_columns_without_axes(frame, accounted):
        if not varies(candidate):
            continue
        cardinality = int(frame[candidate].nunique(dropna=True))
        if cardinality > _MAX_FOLDED_TIER_VALUES:
            logger.warning(
                "Scorecard layout: tier '%s' has %d values; folding it into the grid would be unreadable. "
                "Name it as an axis or omit it from the data.",
                candidate,
                cardinality,
            )
            continue
        cols = [*cols, candidate]

    return str(resolved_x), str(resolved_y), rows, cols


#: A leftover tier is only folded into the grid when it is small enough to read.
_MAX_FOLDED_TIER_VALUES = 64


def grouping_columns_without_axes(
    frame: pd.DataFrame, accounted: Iterable[str]
) -> List[str]:
    """Grouping columns that are not yet an axis or a band, in frame order."""
    used = {str(name) for name in accounted}
    return [column for column in grouping_columns(frame) if column not in used]


def scorecard_frame_from_rows(
    results_by_task: Mapping[str, Any],
    labels: Optional[Mapping[str, str]] = None,
    *,
    rows_key: str = "rows",
    variable_column: str = "variable",
) -> pd.DataFrame:
    """Concatenate per-task result rows into one long scorecard frame.

    Each task contributes a mapping that carries its records under ``rows_key``
    (a list of dicts, or a DataFrame). Records already long-format are
    concatenated directly, so this accommodates bootstrap uncertainty output as
    well as plain per-cell statistics.

    Parameters
    ----------
    results_by_task
        ``{task_name: {"rows": [...]}}`` or ``{task_name: DataFrame}``.
    labels
        Optional ``{task_name: display label}``. The label replaces the
        variable tier for that task, which is how a figure keeps units legible
        when it mixes temperature and wind.
    rows_key
        Key holding the records.
    variable_column
        Column to relabel. When absent, a column of the label name is created.

    Returns
    -------
    pandas.DataFrame
        Concatenated, type-normalized long frame. Numeric value columns are
        coerced; ``status`` defaults to ``"available"``.
    """
    labels = labels or {}
    frames: List[pd.DataFrame] = []
    for task_name, payload in results_by_task.items():
        records = None
        if isinstance(payload, pd.DataFrame):
            records = payload
        elif isinstance(payload, Mapping):
            records = payload.get(rows_key)
        if records is None:
            logger.warning(
                "Scorecard frame: '%s' carried no '%s' records.", task_name, rows_key
            )
            continue
        task_frame = (
            records.copy()
            if isinstance(records, pd.DataFrame)
            else pd.DataFrame(list(records))
        )
        if task_frame.empty:
            continue
        for column in ("region", "lead_day", "metric", "model"):
            if column in task_frame:
                task_frame[column] = task_frame[column].astype(str)

        label = labels.get(str(task_name))
        if variable_column in task_frame:
            task_frame[variable_column] = task_frame[variable_column].astype(str)
            if label:
                task_frame[variable_column] = str(label)
            else:
                task_frame[variable_column] = task_frame[variable_column].map(
                    lambda value: labels.get(str(value), str(value))
                )
        elif label:
            task_frame[variable_column] = str(label)
        frames.append(task_frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    for column in _VALUE_COLUMNS:
        if column in combined:
            combined[column] = pd.to_numeric(combined[column], errors="coerce")
    if "status" not in combined:
        combined["status"] = "available"
    combined["status"] = combined["status"].fillna("available").astype(str)
    return combined


def scale_values_per_group(
    frame: pd.DataFrame,
    group_cols: Sequence[str],
    *,
    value_col: str = "value",
) -> tuple[pd.Series, pd.Series]:
    """Map values to ``[0, 1]`` within each group for colouring.

    A row band carries one statistic and one variable, so its cells share a
    unit. Across bands the units differ (K next to Pa next to %), and a single
    colour scale would flatten 3 K against 20,000 Pa. Scaling within the band
    keeps the colour meaningful while the original value is still available for
    the cell annotation.

    Parameters
    ----------
    frame
        Long-format scorecard data.
    group_cols
        Columns whose combination defines a colour block; groups absent from the
        frame are ignored.
    value_col
        Column holding the values to scale.

    Returns
    -------
    tuple of pandas.Series
        ``(scaled, raw)``, both aligned with ``frame``. A block with no spread
        maps to ``0.5`` rather than dividing by zero.
    """
    raw = frame[value_col].astype(float)
    columns = [column for column in group_cols if column in frame]
    if not columns:
        return raw, raw
    low = raw.groupby([frame[column] for column in columns]).transform("min")
    high = raw.groupby([frame[column] for column in columns]).transform("max")
    span = (high - low).where(high > low)
    scaled = ((raw - low) / span).fillna(0.5)
    return scaled.astype(float), raw


def low_sample_mask(
    frame: pd.DataFrame, min_n: float, *, count_col: str = "n"
) -> pd.Series:
    """Boolean mask of cells resting on fewer than ``min_n`` samples.

    A long-lead score computed from a few dozen pairs must not read like a
    short-lead score computed from thousands, so figures mark these cells.
    Rows without a count are not flagged (absence of a count is not evidence of
    a thin sample).
    """
    if count_col not in frame:
        return pd.Series(False, index=frame.index)
    counts = frame[count_col].astype(float)
    return counts.notna() & (counts < float(min_n))


def value_columns(frame: pd.DataFrame) -> List[str]:
    """Columns of ``frame`` that hold one scalar per cell rather than a key."""
    return [column for column in _VALUE_COLUMNS if column in frame]


def grouping_columns(frame: pd.DataFrame) -> List[str]:
    """Columns of ``frame`` that classify cells (safe to group or pivot by).

    Value and comparison-context columns are excluded: pivoting on a score or on
    the reference model's name would not describe a cell. Floating-point columns
    are excluded too — a per-cell measurement (a score, an interval bound, a
    count) is never a grouping key, and treating one as a header band produces a
    garbled grid of numbers instead of labels.
    """
    return [
        str(column)
        for column in frame.columns
        if str(column) not in (*_VALUE_COLUMNS, *_CONTEXT_COLUMNS)
        and frame[column].dtype.kind != "f"
    ]


def _variation_summary(frame: pd.DataFrame) -> dict[str, int]:
    """Number of distinct values per grouping column (diagnostic helper)."""
    return {
        column: int(frame[column].nunique(dropna=True))
        for column in grouping_columns(frame)
    }


__all__ = [
    "grouping_columns_without_axes",
    "grouping_columns",
    "infer_scorecard_axes",
    "low_sample_mask",
    "scale_values_per_group",
    "scorecard_frame_from_rows",
    "value_columns",
]
