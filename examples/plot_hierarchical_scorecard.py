"""Generate a dense scorecard in the METviewer R renderer's visual style."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from monet_stats.uncertainty import paired_block_bootstrap

from monet_plots.plots.scorecard import ScorecardPlot

PRESSURE_LEVELS = ["P10", "P20", "P50", "P100", "P200", "P500", "P700", "P850", "P1000"]
REGIONS = ["N. American", "N. Hemisphere", "S. Hemisphere", "Tropics"]
LEADS = ["Day 1", "Day 3", "Day 5", "Day 6", "Day 8", "Day 10"]
LEAD_HOURS = [24, 72, 120, 144, 192, 240]
N_BOOT = 2000
CONFIDENCE_LEVEL = 0.95

ROW_GROUPS = [
    (
        "Anom Corr",
        "correlation",
        "higher",
        {
            "Heights": ["P250", "P500", "P700", "P1000"],
            "Vector Wind": ["P250", "P500", "P850"],
            "Temp": ["P250", "P500", "P850"],
            "MSLP": ["MSL"],
        },
    ),
    (
        "RMSE",
        "RMSE",
        "lower",
        {
            "Heights": PRESSURE_LEVELS,
            "Temp": PRESSURE_LEVELS,
        },
    ),
    (
        "VL1L2_RMSE",
        "RMSE",
        "lower",
        {
            "Vector Wind": PRESSURE_LEVELS,
        },
    ),
    (
        "Bias",
        "MB",
        "target",
        {
            "Heights": PRESSURE_LEVELS,
            "Wind Speed": PRESSURE_LEVELS,
            "Temp": PRESSURE_LEVELS,
        },
    ),
]


def _correlation(observations, forecast):
    return float(np.corrcoef(observations, forecast)[0, 1])


def _cell_metadata():
    records = []
    for statistic, _metric, _direction, variables in ROW_GROUPS:
        for variable, levels in variables.items():
            for level in levels:
                for region in REGIONS:
                    for lead in LEADS:
                        records.append(
                            {
                                "metric": statistic,
                                "variable": variable,
                                "level": level,
                                "region": region,
                                "lead": lead,
                            }
                        )
    return pd.DataFrame(records)


def make_table(seed=42):
    """Build paired synthetic scores, intervals and confidence tiers."""
    rng = np.random.default_rng(seed)
    pieces = []
    metadata = _cell_metadata()
    start = 0
    region_noise_ratios = [0.55, 0.92, 1.3, 0.72]
    region_correlation = [0.9, 0.65, 0.87, 0.74]
    region_forecast_bias = [0.08, 0.42, -0.28, 0.54]
    control_bias = 0.48

    for statistic, metric, direction, variables in ROW_GROUPS:
        count = (
            sum(len(levels) for levels in variables.values())
            * len(REGIONS)
            * len(LEADS)
        )
        group_meta = metadata.iloc[start : start + count].reset_index(drop=True)
        start += count
        n_time = 48
        observations = rng.normal(0, 1, size=(count, n_time))
        control = np.empty_like(observations)
        forecast = np.empty_like(observations)

        for cell_index, row in group_meta.iterrows():
            region_index = REGIONS.index(row.region)
            lead_index = LEADS.index(row.lead)
            lead_factor = [0.9, 0.96, 1.0, 1.04, 1.12, 1.18][lead_index]
            obs = observations[cell_index]
            if statistic == "Anom Corr":
                control[cell_index] = 0.72 * obs + rng.normal(0, 0.75, n_time)
                forecast[cell_index] = region_correlation[
                    region_index
                ] * obs + rng.normal(0, 0.72, n_time)
            elif direction == "target":
                control[cell_index] = obs + control_bias + rng.normal(0, 0.35, n_time)
                forecast[cell_index] = (
                    obs
                    + region_forecast_bias[region_index] * lead_factor
                    + rng.normal(0, 0.35, n_time)
                )
            else:
                control_error = rng.normal(0, 0.8, n_time)
                control[cell_index] = obs + control_error
                ratio = max(0.35, region_noise_ratios[region_index] * lead_factor)
                forecast[cell_index] = (
                    obs + ratio * control_error + rng.normal(0, 0.16, n_time)
                )

        # One finite score with one common pair is explicitly unavailable.
        unavailable = (
            (group_meta.metric == "VL1L2_RMSE")
            & (group_meta.variable == "Vector Wind")
            & (group_meta.level == "P850")
            & (group_meta.region == "S. Hemisphere")
            & (group_meta.lead == "Day 10")
        )
        for cell_index in np.flatnonzero(unavailable.to_numpy()):
            observations[cell_index, 1:] = np.nan
            forecast[cell_index, 1:] = np.nan
            control[cell_index, 1:] = np.nan

        obs_da = xr.DataArray(observations, dims=("cell", "time"))
        forecast_da = xr.DataArray(forecast, dims=("cell", "time"))
        control_da = xr.DataArray(control, dims=("cell", "time"))
        result = paired_block_bootstrap(
            obs_da,
            forecast_da,
            control_da,
            metric=_correlation if metric == "correlation" else metric,
            direction=direction,
            target=0 if direction == "target" else None,
            n_boot=N_BOOT,
            block_size=3,
            confidence_level=CONFIDENCE_LEVEL,
            seed=seed,
        )
        group_meta["score"] = result.loss_difference.to_numpy()
        group_meta["effect"] = result.loss_difference.to_numpy()
        group_meta["lower"] = result.loss_lower.to_numpy()
        group_meta["upper"] = result.loss_upper.to_numpy()
        group_meta["status"] = result.status.to_numpy()
        group_meta["availability_reason"] = result.availability_reason.to_numpy()
        group_meta["confidence_level"] = CONFIDENCE_LEVEL
        group_meta["sig_strength"] = result.significance_strength.to_numpy()
        pieces.append(group_meta)

    frame = pd.concat(pieces, ignore_index=True)
    # An absent record becomes a true empty white cell in the matrix.
    missing_cell = (
        (frame.metric == "Anom Corr")
        & (frame.variable == "Heights")
        & (frame.level == "P250")
        & (frame.region == "N. American")
        & (frame.lead == "Day 1")
    )
    row_order = {}
    for statistic, _metric, _direction, variables in ROW_GROUPS:
        for variable, levels in variables.items():
            for level in levels:
                row_order[(statistic, variable, level)] = len(row_order)
    column_order = {
        (region, lead): region_index * len(LEADS) + lead_index
        for region_index, region in enumerate(REGIONS)
        for lead_index, lead in enumerate(LEADS)
    }
    frame["_row_order"] = [
        row_order[(row.metric, row.variable, row.level)]
        for row in frame.itertuples(index=False)
    ]
    frame["_column_order"] = [
        column_order[(row.region, row.lead)] for row in frame.itertuples(index=False)
    ]
    return (
        frame.loc[~missing_cell]
        .sort_values(["_row_order", "_column_order"], kind="stable")
        .drop(columns=["_row_order", "_column_order"])
        .reset_index(drop=True)
    )


def render(output=Path("scorecard-output")):
    output.mkdir(parents=True, exist_ok=True)
    frame = make_table()
    display_frame = frame.assign(
        row_detail=frame["variable"].astype(str) + " / " + frame["level"].astype(str),
        hemisphere=frame["region"].map(
            {
                "N. American": "Northern Hemisphere",
                "N. Hemisphere": "Northern Hemisphere",
                "S. Hemisphere": "Southern Hemisphere",
                "Tropics": "Tropics",
            }
        ),
    )
    variants = [
        # Two-level rows (metric → variable/level) and two-level columns (region → lead).
        ("hierarchy-two-levels", "row_detail", ["metric"], ["region"]),
        # Reference shape: three row levels and two column levels.
        ("hierarchical-scorecard", "level", ["metric", "variable"], ["region"]),
        # Add a geographic parent above region for a third column level.
        (
            "hierarchy-three-column-levels",
            "level",
            ["metric", "variable"],
            ["hemisphere", "region"],
        ),
    ]
    for name, y_column, row_groups, col_groups in variants:
        fig = ScorecardPlot(figsize=(9, 12), layout="constrained")
        fig.plot(
            display_frame,
            "lead",
            y_column,
            "score",
            row_groups=row_groups,
            col_groups=col_groups,
            effect_col="effect",
            lower_col="lower",
            upper_col="upper",
            status_col="status",
            sig_strength_col="sig_strength",
            confidence_level=CONFIDENCE_LEVEL,
            metviewer_style=True,
            subtitle="for PR4RN_1405 and GFS2016",
            date_range="2014-05-20 00:00:00 - 2014-07-30 00:00:00",
            annot=False,
        )
        fig.save(output / f"{name}.png", dpi=110)
        fig.save(output / f"{name}.pdf")
        fig.close()
    frame.to_csv(output / "hierarchical-scorecard.csv", index=False)


if __name__ == "__main__":
    render()
