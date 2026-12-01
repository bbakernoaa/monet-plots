# Feature Specification: Hierarchical model-comparison scorecards

**Created**: 2026-11-30
**Status**: Draft
**Input**: METviewer-like nested groups and statistical significance, with calculations owned by monet-stats.

**Visual reference**: METviewer R's `GraphicalOutputManager` table structure: a compact bordered table, merged hierarchy cells, discrete significance backgrounds, and threshold-specific triangle symbols. Typography, title alignment and label colors follow the active MONET-plots style.

## User Scenarios & Testing

### P1: Navigate nested comparisons
A scientist compares models across statistics, variables and levels, and across regions and lead times, in one readable scorecard.

**Acceptance**: Given three row levels and two column levels, the scorecard displays ordered, correctly aligned labels and boundaries for each level, including repeated labels belonging to different parents and missing combinations.

### P1: Interpret significance
A scientist distinguishes improvement, degradation, non-significance, and unavailable results for each comparison.

**Acceptance**: Given comparison results and confidence bounds, the plot displays the configured significance and direction indicators with an explanatory legend; missing bounds are not treated as non-significance. Metric-specific interpretations handle lower-is-better, higher-is-better, and distance from a target.

### P2: Compute paired comparisons
A scientist calculates uncertainty for model performance against common observations using monet-stats, then displays the result using monet-plots.

**Acceptance**: Paired forecast, control, and observations produce a reproducible score difference, confidence interval and common paired count for each retained group. A known identical-model case yields zero difference and interval. Unusable or insufficient samples are identified as unavailable. The user can supply externally calculated results instead.

### P2: Preserve existing workflows
Existing simple and grouped scorecards continue to work. Users can choose values, symbols and legends and export the figure through existing workflows.

## Edge Cases

- Unequal coordinate alignment, missing model or observation values, insufficient common samples, invalid or non-finite metrics, and degenerate bootstrap samples.
- Nonuniform nested groups, repeated child names, arbitrary ordering, missing cells and duplicate cell keys.
- Confidence interval includes or touches zero; significance is unavailable when the interval is unavailable.
- Bias requires comparing distance to the target rather than assuming a signed difference alone indicates improvement.
- Temporal dependence affects resampling assumptions and must be documented.

## Functional Requirements

- **FR-001**: Scorecards must accept zero or more grouping fields on each axis, with the required row and column fields providing the leaf levels; display every supplied hierarchy with labels and boundaries; and retain user-specified or input order.
- **FR-002**: Each cell must correspond to one complete row and column key; duplicate keys must be rejected with an actionable error.
- **FR-003**: Users must be able to display a numeric effect, directional symbol, significance category, or a combination, with a legend describing the meaning and confidence level.
- **FR-004**: The plot must distinguish missing comparison data, unavailable significance interval or strength, significant improvement, significant degradation, and non-significant comparison.
- **FR-005**: Improvement direction must be specified per metric, including a target value where relevant; an unspecified direction must not imply a winner.
- **FR-006**: monet-stats owns calculation of comparison uncertainty. Paired comparisons must use common valid observation/forecast/control cases, shared resamples, a reproducible seed, and a user-specified confidence level and block size.
- **FR-007**: Results must identify effect, confidence bounds, paired count, metric, model ordering, confidence level, method and resampling settings; insufficient data and failed calculations must be identifiable.
- **FR-008**: The plot must accept externally computed comparison results without requiring statistical calculations or a dependency on monet-stats.
- **FR-009**: Existing scorecard calls and their existing significance-flag behavior must remain supported.
- **FR-010**: Provide a documented end-to-end example and verify nested label alignment, direction, interval interpretation, missing values and compatibility.
- **FR-011**: Provide a METviewer-style table renderer with merged row and column headers, black cell borders, discrete gray/green/pink significance fills, the 95/99/99.9% symbol conventions, model/date title lines, and a significance legend; retain the continuous heatmap rendering for existing workflows.

- **FR-012**: The METviewer-style table renderer must support any number of row and column grouping fields, including no additional group fields, without requiring nested groups on either axis.
- **FR-013**: The significance key must clearly identify all significance tiers, no significant difference, and unavailable results; hierarchy examples must show multiple row/column depths for comparison.

## Key Entities

- **Comparison**: Metric, model and control, effect, uncertainty, paired count, method and comparison direction.
- **Hierarchy**: Ordered row or column paths that identify each cell, including parent context.

## Success Criteria

- **SC-001**: An example with three row levels and two column levels renders all supplied cells and labels in the specified order, with no duplicate or misaligned entries.
- **SC-002**: Reference examples cover improvement, degradation, non-significance, missing significance, missing data and a target-oriented metric with correct indicators.
- **SC-003**: A seeded paired comparison reproduces identical results on repeated execution and preserves the common paired sample count.
- **SC-004**: Existing scorecard examples and focused tests remain functional.

## Scope and Assumptions

Existing `paired_block_bootstrap` is the starting point for percentile intervals; the first version uses its interval-based significance interpretation, with block size and dependence assumptions explicit. Exact METviewer p-value or EMC/NCAR algorithm parity, database integration and XML configuration are outside this initial scope. The scientific details of minimum sample thresholds and handling degenerate resamples require resolution during planning and validation. No change to existing metric semantics is implied.
