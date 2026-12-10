"""Long-frame scorecard helpers: axis inference, frame adaptation, scaling.

These live in monet-plots because they describe how to lay out and colour a
scorecard, not how any particular workflow computes its statistics. The tests
deliberately use arbitrary tier names so a regression that assumes particular
workflow columns (region/metric/model) fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monet_plots.verification_frames import (
    grouping_columns,
    infer_scorecard_axes,
    low_sample_mask,
    scale_values_per_group,
    scorecard_frame_from_rows,
    value_columns,
)


def _frame(tiers, n=100.0):
    """Build a long frame from the cartesian product of ``tiers``."""
    import itertools

    keys = list(tiers)
    rows = []
    for index, combo in enumerate(itertools.product(*(tiers[key] for key in keys))):
        row = dict(zip(keys, combo))
        row["value"] = float(index + 1)
        row["n"] = n
        rows.append(row)
    return pd.DataFrame(rows)


def test_statistic_becomes_a_row_band():
    """The statistic carries units, so it is the row band by default."""
    frame = _frame(
        {"metric": ["rmse", "mb"], "variable": ["A", "B"], "region": ["X", "Y"]}
    )
    x, y, rows, cols = infer_scorecard_axes(frame, x="region", y="variable")
    assert (x, y) == ("region", "variable")
    assert rows == ["metric"]
    assert cols == []


def test_unnamed_axis_is_inferred_from_variation():
    """With no axis named, the widest varying tier becomes the column axis."""
    frame = _frame({"metric": ["rmse"], "variable": ["A"], "region": ["X", "Y", "Z"]})
    x, y, rows, cols = infer_scorecard_axes(frame)
    assert x == "region"
    assert y == "variable"


def test_explicit_axis_is_never_moved():
    """An explicit axis is a layout decision and must be honoured."""
    frame = _frame({"metric": ["rmse", "mb"], "variable": ["A"], "region": ["X", "Y"]})
    x, y, rows, cols = infer_scorecard_axes(frame, x="metric", y="region")
    assert (x, y) == ("metric", "region")
    # metric is the axis, so it must not also appear as a band.
    assert "metric" not in rows


def test_bands_never_duplicate_an_axis():
    """A tier cannot be both an axis and a header band."""
    frame = _frame(
        {"metric": ["rmse", "mb"], "variable": ["A", "B"], "region": ["X", "Y"]}
    )
    x, y, rows, cols = infer_scorecard_axes(
        frame, x="region", y="variable", row_groups=["metric"]
    )
    assert x not in (*rows, *cols)
    assert y not in (*rows, *cols)


def test_require_model_tier_separates_models():
    """Two models compared to one reference cannot share a cell."""
    frame = _frame(
        {"metric": ["rmse"], "variable": ["A"], "region": ["X"], "model": ["m1", "m2"]}
    )
    _, _, rows, _ = infer_scorecard_axes(
        frame, x="region", y="variable", require_model_tier=True
    )
    assert rows[0] == "model"

    _, _, plain, _ = infer_scorecard_axes(frame, x="region", y="variable")
    assert "model" not in plain


def test_axes_must_differ():
    """Asking for the same tier on both axes resolves to a usable pair."""
    frame = _frame({"metric": ["rmse"], "variable": ["A", "B"], "region": ["X"]})
    x, y, _, _ = infer_scorecard_axes(frame, x="variable", y="variable")
    assert x != y


def test_frame_from_rows_concatenates_and_relabels():
    """Per-task rows are concatenated, with the task label naming the variable."""
    results = {
        "temp": {
            "rows": [
                {
                    "metric": "rmse",
                    "region": "X",
                    "lead_day": "0",
                    "model": "m1",
                    "value": 1.0,
                    "n": 10,
                }
            ]
        },
        "wind": {
            "rows": [
                {
                    "metric": "rmse",
                    "region": "X",
                    "lead_day": "0",
                    "model": "m1",
                    "value": 2.0,
                    "n": 20,
                }
            ]
        },
    }
    frame = scorecard_frame_from_rows(
        results, {"temp": "T2m (K)", "wind": "WSPD (m/s)"}
    )
    assert len(frame) == 2
    assert set(frame["variable"]) == {"T2m (K)", "WSPD (m/s)"}
    assert frame["status"].eq("available").all()


def test_frame_from_rows_coerces_numeric_columns():
    """Values arriving as strings are coerced, so colouring cannot fail later."""
    results = {
        "t": {
            "rows": [
                {
                    "metric": "rmse",
                    "variable": "A",
                    "value": "1.5",
                    "effect": "0.2",
                    "lower": "-0.1",
                    "upper": "0.4",
                }
            ]
        }
    }
    frame = scorecard_frame_from_rows(results)
    for column in ("value", "effect", "lower", "upper"):
        assert frame[column].dtype.kind == "f"


def test_frame_from_rows_empty_when_no_tasks():
    """No usable input yields an empty frame rather than raising."""
    assert scorecard_frame_from_rows({}).empty
    assert scorecard_frame_from_rows({"t": {"rows": []}}).empty


def test_scale_is_per_group_not_global():
    """Each block is scaled independently so mixed units stay comparable."""
    frame = pd.DataFrame(
        {
            "variable": ["A", "A", "B", "B"],
            "value": [1.0, 3.0, 1000.0, 2000.0],
        }
    )
    scaled, raw = scale_values_per_group(frame, ["variable"])
    assert scaled.iloc[0] == pytest.approx(0.0)
    assert scaled.iloc[1] == pytest.approx(1.0)
    assert scaled.iloc[2] == pytest.approx(0.0)
    assert scaled.iloc[3] == pytest.approx(1.0)
    np.testing.assert_allclose(raw.values, [1.0, 3.0, 1000.0, 2000.0])


def test_scale_flat_group_maps_to_midpoint():
    """A block with no spread has no ranking; it maps to the middle, not NaN."""
    frame = pd.DataFrame({"variable": ["A", "A"], "value": [5.0, 5.0]})
    scaled, _ = scale_values_per_group(frame, ["variable"])
    assert scaled.tolist() == [0.5, 0.5]


def test_low_sample_mask_flags_only_thin_cells():
    """Cells below the threshold are flagged; absent counts are not."""
    frame = pd.DataFrame({"n": [10.0, 500.0, np.nan]})
    mask = low_sample_mask(frame, 30)
    assert mask.tolist() == [True, False, False]


def test_low_sample_mask_without_count_column():
    """No count column means nothing is claimed thin."""
    assert not low_sample_mask(pd.DataFrame({"value": [1.0]}), 30).any()


def test_value_and_grouping_columns_are_disjoint():
    """Scalars and comparison context are not grouping keys."""
    frame = pd.DataFrame(
        {
            "metric": ["rmse"],
            "variable": ["A"],
            "value": [1.0],
            "n": [10.0],
            "effect": [0.1],
            "lower": [0.0],
            "upper": [0.2],
            "reference": ["base"],
        }
    )
    groups = grouping_columns(frame)
    assert set(groups) == {"metric", "variable"}
    assert set(value_columns(frame)) == {"value", "n", "effect", "lower", "upper"}
    assert not set(groups) & set(value_columns(frame))


def test_numeric_per_cell_scalar_is_not_a_header_band():
    """A float column (a score, a bound, a carried reference score) is not a tier.

    Treating one as a grouping band folds it into the column header and produces
    a garbled grid of numbers instead of region/lead labels.
    """
    frame = pd.DataFrame(
        {
            "metric": ["rmse", "rmse"],
            "variable": ["A", "A"],
            "region": ["X", "Y"],
            "model": ["m1", "m1"],
            "value": [1.0, 2.0],
            "reference_value": [1.5, 2.5],
        }
    )
    assert "reference_value" not in grouping_columns(frame)
    _, _, rows, cols = infer_scorecard_axes(frame, x="region", y="variable")
    assert "reference_value" not in (*rows, *cols)
