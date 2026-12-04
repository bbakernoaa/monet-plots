import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from monet_plots.plots.scorecard import ScorecardPlot, _rc_fontsize


@pytest.fixture
def clear_figures():
    """Clear all existing figures before and after a test."""
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture
def sample_data():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame(
        {"x": ["a", "b", "a", "b"], "y": ["c", "c", "d", "d"], "val": np.random.rand(4)}
    )


def test_scorecard_plot(clear_figures, sample_data):
    """Test ScorecardPlot."""
    plot = ScorecardPlot()
    plot.plot(data=sample_data, x_col="x", y_col="y", val_col="val")
    assert plot.ax is not None


def test_scorecard_weathermesh_features(clear_figures):
    """Test new WeatherMesh features in ScorecardPlot."""
    data = pd.DataFrame(
        {
            "city": ["Atlanta", "Boston"],
            "lt": [1, 1],
            "diff": [-0.5, 0.5],
            "mod": [2.5, 3.5],
            "obs": [3.0, 3.0],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        data,
        x_col="lt",
        y_col="city",
        val_col="diff",
        annot_cols=["mod", "obs"],
        cbar_labels=("Better", "Worse"),
        key_text="Mod | Obs",
    )
    assert plot.ax is not None
    # Check if annotations combined correctly
    # The annotations are in the artists of the axes or in the heatmap data
    # Heatmap puts annotations as text objects
    texts = [t.get_text() for t in plot.ax.texts]
    assert "2.5 | 3.0" in texts
    assert "3.5 | 3.0" in texts


def test_journal_scorecard_groups_cells_and_labels_missing(clear_figures, tmp_path):
    frame = pd.DataFrame(
        {
            "region": ["East", "East", "East", "West"],
            "metric": ["Temperature", "Temperature", "Wind", "Temperature"],
            "period": ["Day 1", "Day 2", "Day 1", "Day 1"],
            "lead": ["00 Z", "00 Z", "00 Z", "00 Z"],
            "change": [-8.0, 3.0, -2.0, 1.0],
            "significant": [True, False, False, True],
        }
    )
    plot = ScorecardPlot(style="journal", figsize=(7, 4), layout="constrained")
    plot.plot(
        frame,
        "lead",
        "metric",
        "change",
        sig_col="significant",
        row_group="region",
        col_group="period",
        baseline="Control forecast",
        units="%",
        lower_is_better=True,
    )
    assert plot.ax.collections[0].get_array().shape == (3, 2)
    assert plot.ax.collections[0].norm.vmin == -8
    assert plot.ax.collections[0].norm.vmax == 8
    assert "Control forecast" in plot.ax.get_title(loc="left")
    assert "−8.0*" in [item.get_text() for item in plot.ax.texts]
    assert sum(item.get_text() == "—" for item in plot.ax.texts) == 2
    plot.save(tmp_path / "scorecard.pdf")


@pytest.mark.parametrize("style", ["journal", "wiley"])
def test_scorecard_accepts_nullable_scores(clear_figures, style):
    frame = pd.DataFrame(
        {
            "lead": [1, 1],
            "region": ["West", "East"],
            "score": pd.Series([1.0, pd.NA], dtype="Float64"),
        }
    )
    plot = ScorecardPlot(style=style)
    plot.plot(frame, "lead", "region", "score")
    values = plot.ax.collections[0].get_array()
    assert values.mask.sum() == 1


def test_grouped_scorecard_accepts_unscaled_norm(clear_figures, sample_data):
    from matplotlib.colors import Normalize

    plot = ScorecardPlot(style="journal")
    norm = Normalize()
    plot.plot(sample_data, "x", "y", "val", norm=norm)
    assert norm.vmin == sample_data.val.min()
    assert norm.vmax == sample_data.val.max()


def test_grouped_scorecard_applies_labels_key_and_significance_without_numbers(
    clear_figures,
):
    data = pd.DataFrame(
        {
            "lead": [1, 1, 1],
            "cycle": ["Morning", "Evening", "Evening"],
            "metric": ["RMSE", "RMSE", "RMSE"],
            "region": ["West", "West", "East"],
            "score": [-2.0, 3.0, float("nan")],
            "significant": [True, False, True],
        }
    )
    plot = ScorecardPlot(style="journal")
    plot.plot(
        data,
        "lead",
        "metric",
        "score",
        row_group="region",
        col_group="cycle",
        cbar_labels=("Better", "Worse"),
        key_text="Difference from control",
        sig_col="significant",
        annot=False,
    )
    assert plot.ax.collections[0].get_array().shape == (2, 2)
    assert [text.get_text() for text in plot.ax.texts].count("*") == 1
    assert plot.ax.child_axes[0].get_xticklabels()[0].get_text() == "Morning"
    assert "Difference from control" in [text.get_text() for text in plot.ax.texts]
    colorbar = plot.ax.collections[0].colorbar
    assert {"Better", "Worse"} <= {text.get_text() for text in colorbar.ax.texts}


def test_scorecard_masks_cells_before_selecting_scale_and_annotations(clear_figures):
    frame = pd.DataFrame(
        {
            "lead": [1, 2, 1, 2],
            "region": ["East", "East", "West", "West"],
            "score": [-1.0, 99.0, 1.0, 4.0],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "lead",
        "region",
        "score",
        mask=[[False, True], [False, False]],
        fmt="+.0f",
        cbar_kws={"label": "Bias"},
    )
    mesh = plot.ax.collections[0]
    np.testing.assert_array_equal(
        mesh.get_array().mask, [[False, True], [False, False]]
    )
    assert mesh.get_clim() == (-1, 4)
    assert [text.get_text() for text in plot.ax.texts] == ["-1", "+1", "+4"]
    assert mesh.colorbar.ax.get_ylabel() == "Bias"
    assert [label.get_text() for label in plot.ax.get_yticklabels()] == ["East", "West"]


def test_nested_scorecard_repeated_children_and_sparse_cells(clear_figures):
    frame = pd.DataFrame(
        {
            "metric": ["Bias", "Bias", "RMSE"],
            "variable": ["Temp", "Wind", "Temp"],
            "level": ["500", "500", "500"],
            "region": ["East", "West", "East"],
            "lead": ["D1", "D1", "D2"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "lead",
        "level",
        "value",
        row_groups=["metric", "variable"],
        col_groups=["region"],
    )
    assert plot.ax.collections[0].get_array().shape == (3, 3)
    assert [x.get_text() for x in plot.ax.get_yticklabels()] == ["500", "500", "500"]


def test_nested_scorecard_rejects_conflicting_groups(clear_figures, sample_data):
    plot = ScorecardPlot()
    with pytest.raises(ValueError, match="group"):
        plot.plot(sample_data, "x", "y", "val", row_group="x", row_groups=["x"])


def test_nested_scorecard_duplicate_full_keys_rejected(clear_figures):
    frame = pd.DataFrame(
        {"group": ["A", "A"], "row": ["x", "x"], "col": ["c", "c"], "value": [1.0, 2.0]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        ScorecardPlot().plot(frame, "col", "row", "value", row_groups=["group"])


def test_nested_scorecard_respects_first_appearance_within_parent(clear_figures):
    frame = pd.DataFrame(
        {
            "group": ["B", "A", "B"],
            "row": ["y", "z", "x"],
            "col": ["c", "c", "c"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    plot = ScorecardPlot()
    plot.plot(frame, "col", "row", "value", row_groups=["group"])
    assert [label.get_text() for label in plot.ax.get_yticklabels()] == ["y", "x", "z"]


def test_scorecard_comparison_interval_symbols_and_missing(clear_figures):
    frame = pd.DataFrame(
        {
            "row": ["improve", "degrade", "same", "missing"],
            "col": ["x"] * 4,
            "value": [-1.0, 1.0, 0.0, np.nan],
            "effect": [-1.0, 1.0, 0.0, np.nan],
            "low": [-2.0, 0.5, -0.5, np.nan],
            "high": [-0.5, 2.0, 0.5, np.nan],
            "status": ["available", "available", "available", "unavailable"],
            "strength": [0.92, 0.995, 0.0, np.nan],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "col",
        "row",
        "value",
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
    )
    arrows = [t for t in plot.ax.texts if t.get_text() in {"▲", "▼"}]
    assert len(arrows) == 2
    assert arrows[0].get_fontsize() == 5 and arrows[1].get_fontsize() == 9
    assert len(plot.ax.patches) == 1
    assert "increasing bootstrap support" in " ".join(
        t.get_text() for t in plot.ax.texts
    )
    assert "Gray: not significant / unavailable" in " ".join(
        t.get_text() for t in plot.ax.texts
    )


def test_scorecard_comparison_unavailable_cell_symbol(clear_figures):
    frame = pd.DataFrame(
        {
            "row": ["x"],
            "col": ["a"],
            "value": [2.0],
            "effect": [np.nan],
            "lo": [np.nan],
            "hi": [np.nan],
            "status": ["unavailable"],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "col",
        "row",
        "value",
        effect_col="effect",
        lower_col="lo",
        upper_col="hi",
        status_col="status",
    )
    assert len(plot.ax.patches) == 1
    assert plot.ax.patches[0].get_facecolor()[:3] == pytest.approx(
        (0.741176, 0.741176, 0.741176), abs=1e-3
    )
    frame.loc[0, ["effect", "lo", "hi", "status"]] = [-1.0, -2.0, -0.5, np.nan]
    missing_status = ScorecardPlot()
    missing_status.plot(
        frame,
        "col",
        "row",
        "value",
        effect_col="effect",
        lower_col="lo",
        upper_col="hi",
        status_col="status",
    )
    assert [text.get_text() for text in missing_status.ax.texts].count("?") == 1


def test_comparison_interval_touching_zero_is_gray_and_unavailable_is_marked(
    clear_figures,
):
    frame = pd.DataFrame(
        {
            "row": ["touches", "unavailable"],
            "col": ["x", "x"],
            "value": [0.2, 0.4],
            "effect": [0.2, 0.4],
            "low": [0.0, np.nan],
            "high": [0.5, np.nan],
            "status": ["available", "unavailable"],
            "strength": [0.4, np.nan],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "col",
        "row",
        "value",
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
        confidence_level=0.95,
        annot=False,
    )
    assert not [text for text in plot.ax.texts if text.get_text() in {"▲", "▼"}]
    assert [text.get_text() for text in plot.ax.texts].count("?") == 1
    assert len(plot.ax.patches) == 2
    assert "95% CI" in " ".join(text.get_text() for text in plot.ax.texts)


def test_comparison_bounds_order_and_symbol_display_control(clear_figures, tmp_path):
    frame = pd.DataFrame(
        {
            "row": ["improve"],
            "col": ["x"],
            "value": [-1.0],
            "effect": [-1.0],
            "low": [-2.0],
            "high": [-0.5],
            "status": ["available"],
            "strength": [0.98],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "col",
        "row",
        "value",
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
        show_significance=False,
    )
    assert not [text for text in plot.ax.texts if text.get_text() in {"▲", "▼", "?"}]
    assert "−1.0" in [text.get_text() for text in plot.ax.texts]
    plot.save(tmp_path / "comparison.png")
    plot.save(tmp_path / "comparison.pdf")
    assert (tmp_path / "comparison.png").is_file()
    assert (tmp_path / "comparison.pdf").is_file()
    frame.loc[0, "low"], frame.loc[0, "high"] = 1.0, -1.0
    with pytest.raises(ValueError, match="lower_col"):
        ScorecardPlot().plot(
            frame,
            "col",
            "row",
            "value",
            effect_col="effect",
            lower_col="low",
            upper_col="high",
            status_col="status",
        )


@pytest.mark.parametrize("title_text", ["Forecast comparison", ""])
def test_metviewer_table_style_matches_discrete_significance_tiers(
    clear_figures, title_text
):
    from matplotlib.colors import to_hex

    frame = pd.DataFrame(
        {
            "stat": ["RMSE"] * 5,
            "variable": ["Heights"] * 5,
            "level": ["P500", "P700", "P850", "P1000", "P10"],
            "region": ["North"] * 5,
            "lead": ["Day 1", "Day 3", "Day 1", "Day 3", "Day 1"],
            "score": [-1.0, 1.0, -0.2, 0.0, 0.0],
            "effect": [-1.0, 1.0, -0.2, 0.0, 0.0],
            "low": [-1.5, 0.5, -0.7, -0.4, -0.1],
            "high": [-0.5, 1.5, -0.01, 0.4, 0.1],
            "status": [
                "available",
                "available",
                "available",
                "unavailable",
                "available",
            ],
            "strength": [0.9995, 0.995, 0.97, np.nan, 0.2],
        }
    )
    plot = ScorecardPlot(style="journal", figsize=(8, 6), layout="constrained")
    plot.plot(
        frame,
        "lead",
        "level",
        "score",
        row_groups=["stat", "variable"],
        col_groups=["region"],
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
        confidence_level=0.95,
        metviewer_style=True,
        title=title_text,
        subtitle="for Forecast and Control",
        date_range="2014-05-20 - 2014-07-30",
        annot=False,
    )
    texts = [artist.get_text() for artist in plot.ax.texts]
    assert "▲" in texts and "▾" in texts and "?" in texts
    assert not any(text in {"▴", "▼"} for text in texts)
    fills = [to_hex(patch.get_facecolor()).upper() for patch in plot.ax.patches]
    assert "#A9F5A9" in fills and "#BDBDBD" in fills and "#FFFFFF" in fills
    assert any(patch.get_width() == 2 for patch in plot.ax.patches)
    assert any(patch.get_height() == 5 for patch in plot.ax.patches)
    figure_text = " ".join(text.get_text() for text in plot.fig.texts)
    assert "95% bootstrap interval" in figure_text
    legend = plot.fig.legends[0]
    assert legend.get_title().get_text() == "Significance"
    labels = [text.get_text() for text in legend.get_texts()]
    assert len(labels) == 8
    assert set(labels) == {
        "95% better",
        "99% better",
        "99.9% better",
        "No significant difference",
        "95% worse",
        "99% worse",
        "99.9% worse",
        "Unavailable (?)",
    }
    assert legend._ncols == 4
    assert legend.get_texts()[0].get_fontsize() >= 8.5
    title_artists = [text for text in plot.fig.texts if text.get_text() == title_text]
    if title_text:
        assert len(title_artists) == 1
        title = title_artists[0]
        assert title.get_fontsize() == 9
        assert title.get_fontfamily() == ["DejaVu Sans"]
        assert title.get_ha() == "center"
        assert title.get_color() != "#ed3338"
    else:
        assert title_artists == []
    subtitle_artist = next(
        text for text in plot.fig.texts if text.get_text() == "for Forecast and Control"
    )
    # Metadata lines step by their rendered font height (figure-fraction), so a
    # short few-row table does not collide title and subtitle.
    height = float(plot.fig.get_size_inches()[1])
    if title_text:
        step = max(0.025, (title_artists[0].get_fontsize() * 1.45 / 72.0) / height)
        assert subtitle_artist.get_position()[1] == pytest.approx(0.985 - step)
    else:
        assert subtitle_artist.get_position()[1] == 0.985
    # Height follows the row count instead of a fixed page-tall minimum.
    assert height >= 5.0


def test_scorecard_comparison_requires_all_columns(clear_figures, sample_data):
    with pytest.raises(ValueError, match="provided together"):
        ScorecardPlot().plot(sample_data, "x", "y", "val", effect_col="val")


@pytest.mark.parametrize("row_depth,col_depth", [(0, 0), (1, 0), (0, 1), (3, 3)])
def test_metviewer_style_supports_arbitrary_group_depths(
    clear_figures, row_depth, col_depth
):
    records = []
    for row_index in range(2):
        for col_index in range(2):
            row = {f"row_group_{level}": f"R{row_index}" for level in range(row_depth)}
            col = {f"col_group_{level}": f"C{col_index}" for level in range(col_depth)}
            records.append(
                {
                    **row,
                    **col,
                    "row": f"row_{row_index}",
                    "column": f"column_{col_index}",
                    "score": float(row_index - col_index),
                    "effect": float(row_index - col_index),
                    "low": float(row_index - col_index - 0.5),
                    "high": float(row_index - col_index + 0.5),
                    "status": "available",
                    "strength": 0.5,
                }
            )
    frame = pd.DataFrame(records)
    plot = ScorecardPlot()
    group_kwargs = {}
    if row_depth:
        group_kwargs["row_groups"] = [
            f"row_group_{level}" for level in range(row_depth)
        ]
    if col_depth:
        group_kwargs["col_groups"] = [
            f"col_group_{level}" for level in range(col_depth)
        ]
    plot.plot(
        frame,
        "column",
        "row",
        "score",
        **group_kwargs,
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
        metviewer_style=True,
        annot=False,
    )
    assert len(plot.ax.patches) >= 4
    assert (
        len([text for text in plot.ax.texts if text.get_text() in {"row_0", "row_1"}])
        == 2
    )


def test_metviewer_style_marks_missing_strength_unknown_for_significant_interval(
    clear_figures,
):
    from matplotlib.colors import to_hex

    frame = pd.DataFrame(
        {
            "row": ["R1"],
            "column": ["C1"],
            "score": [-1.0],
            "effect": [-1.0],
            "low": [-1.5],
            "high": [-0.5],
            "status": ["available"],
            "strength": [np.nan],
        }
    )
    plot = ScorecardPlot()
    plot.plot(
        frame,
        "column",
        "row",
        "score",
        effect_col="effect",
        lower_col="low",
        upper_col="high",
        status_col="status",
        sig_strength_col="strength",
        confidence_level=0.95,
        metviewer_style=True,
    )

    assert [text.get_text() for text in plot.ax.texts].count("?") == 1
    cell = next(
        patch for patch in plot.ax.patches if patch.get_x() >= 1 and patch.get_y() >= 1
    )
    assert to_hex(cell.get_facecolor()).upper() == "#FFFFFF"


def test_rc_fontsize_accepts_named_sizes():
    """Styles may set named rcParams font sizes; reading them must not crash."""
    import matplotlib as mpl

    old = mpl.rcParams["legend.fontsize"]
    try:
        mpl.rcParams["legend.fontsize"] = "medium"
        assert _rc_fontsize("legend.fontsize") > 0
        mpl.rcParams["legend.fontsize"] = 11.0
        assert _rc_fontsize("legend.fontsize") == 11.0
    finally:
        mpl.rcParams["legend.fontsize"] = old
