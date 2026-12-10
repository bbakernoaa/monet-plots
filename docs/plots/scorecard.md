# Scorecard

The `ScorecardPlot` provides a grid-based summary of model performance across multiple metrics and models. Scorecards are high-level summary tools used to compare different model versions or configurations. They often use color coding (e.g., green for improvement, red for degradation) to provide a quick assessment of performance changes.

`ScorecardPlot` accepts long-form cell values. `row_groups` and `col_groups` accept zero or more ordered outer-to-inner hierarchy fields; the `y_col` and `x_col` are always the innermost row and column levels. Any number of levels is supported, including three or more and no added grouping fields. For comparison indicators, supply `effect_col`, `lower_col`, `upper_col`, and `status_col` together. Effects and bounds must be in loss space: a negative interval indicates forecast improvement and a positive interval indicates control improvement. An interval that includes or touches zero is not significant.

Set `metviewer_style=True` to use METviewer R's bordered table layout and discrete significance tiers while retaining the active MONET-plots style for typography, title alignment, and label colors. The table uses merged hierarchy labels and black grid lines. An available 95% result fills the cell green for improvement or pink for degradation; 99% uses a small triangle; 99.9% uses a full triangle. Valid non-significant results are gray; unavailable intervals or significance strength are white with a `?` marker; missing data is white without a marker. Pass `subtitle` and `date_range` for identifying context; the METviewer-style layout does not add a default plot title. Its two-row significance key uses larger labels for better/worse thresholds, non-significance, and unavailable cells. `confidence_level` appears in the footer.

The continuous heatmap remains available by default. In either layout, `show_significance=False` hides significance indicators independently of numeric annotations; `annot=False` hides numeric annotations independently of significance. The strength column should contain a 0–1 confidence measure, such as `significance_strength` from `monet_stats.paired_block_bootstrap`.

See [the hierarchical comparison example](../gallery/plot_hierarchical_scorecard.md) for reproducible images comparing two-level, three-row/two-column-level, and three-row/three-column-level layouts, alongside a multi-metric dataset with target-oriented bias, sparse cells, and PNG/PDF export. Comparison data can be prepared with `monet_stats.uncertainty.paired_block_bootstrap`; convert its dataset to a table and attach the row and column labels before plotting. The bootstrap sign-confidence measure is a visual strength tier, not a calibrated p-value. monet-stats is not a required dependency of monet-plots.

## Classes

::: monet_plots.plots.scorecard.ScorecardPlot
