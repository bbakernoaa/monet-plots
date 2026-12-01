# Tasks: Hierarchical model-comparison scorecards

**Inputs**: [spec](spec.md), [plan](plan.md), [contract](contracts/comparison.md), [data model](data-model.md), [quickstart](quickstart.md). Paths below are relative to `/workspace`.

## Setup

- [x] T001 Inspect both checkout status and revisions, existing instructions, and provision or locate test environments for `monet-plots/pyproject.toml` and `monet-stats/pyproject.toml`; record baseline scorecard and uncertainty test results, preserving existing changes.

## US1: Navigate nested comparisons (P1)

**Independent test**: Render three row levels and two column levels from a sparse, irregular table with repeated child labels and verify order, parent spans and cell alignment.

- [x] T002 [US1] Add focused tests in `monet-plots/tests/plots/test_scorecard.py` for ordered nested paths, repeated labels under separate parents, irregular groups, missing combinations, duplicate keys and conflicting legacy/new grouping options; establish the new tests fail for the intended reason.
- [x] T003 [US1] Extend `monet-plots/src/monet_plots/plots/scorecard.py` with `row_groups` and `col_groups`, ordered full-prefix paths, validation and nested headers and boundaries; run T002 and existing scorecard tests to confirm passing behavior.

## US2: Interpret significance (P1)

**Independent test**: Plot externally supplied comparisons representing improvement, degradation, non-significance, missing comparison and unavailable significance with a readable legend.

- [x] T004 [US2] Add tests in `monet-plots/tests/plots/test_scorecard.py` for negative and positive loss effects, intervals excluding or touching zero, missing bounds/status, invalid interval order, independent numeric and symbol display, mixed metrics, legend and PNG/PDF output; confirm new tests fail before implementation.
- [x] T005 Implement comparison inputs and distinct visual states with `effect_col`, `lower_col`, `upper_col`, and `status_col`; validate inputs and pass T004 and existing tests without a monet-stats dependency.

## US3: Calculate paired comparisons (P2)

**Independent test**: Given common observations and two forecasts, verify seeded results, paired counts and confidence bounds including target-oriented scores, identical models and unavailable cases.

- [x] T006 [P] [US3] Add tests in `monet-stats/tests/test_uncertainty.py` for common finite triplets and coordinate alignment, seeded repeatability, retained dimensions, custom metrics, lower/higher/target loss, manual shared resampling reference, zero-width identical-model intervals, insufficient and non-finite resamples, invalid settings, Dask laziness and chunk parity; confirm new tests fail before implementation.
- [x] T007 [US3] Extend `monet-stats/src/monet_stats/uncertainty.py` according to `monet-plots/specs/002-metviewer-scorecard/contracts/comparison.md`: preserve existing raw outputs; calculate each model's transformed loss per shared resample; add loss fields, status and reproducibility metadata; validate parameters and run T006 and existing uncertainty tests.
- [x] T008 [US3] Extend `monet-stats/src/monet_stats/accessor.py` and relevant tests in `monet-stats/tests/test_uncertainty.py` to forward new comparison settings and preserve lazy results; verify accessor and direct calls agree.

## US4: Preserve existing workflows (P2)

**Independent test**: Run existing simple, grouped and Boolean-significance scorecard calls and verify their existing output and behavior.

- [x] T009 [US4] Add any missing compatibility assertions for legacy grouping and `sig_col` to `monet-plots/tests/plots/test_scorecard.py`; run the complete focused scorecard suite and fix regressions in `monet-plots/src/monet_plots/plots/scorecard.py`.

## Integration and documentation

- [x] T010 Create a reproducible end-to-end grouped comparison example in `monet-plots/examples/plot_hierarchical_scorecard.py` and document its use in `monet-plots/docs/plots/scorecard.md`, including multiple metrics, target direction, missing cells, confidence level and export; verify table-to-cell mapping and PNG/PDF output with both local packages.
- [x] T011 Document comparison outputs, common pairing, interval interpretation, minimum-pair limitation, block dependence and multiple-comparison limitations in `monet-stats/docs/api/uncertainty.md`; verify examples match the implemented API.
- [x] T012 Run the focused tests and end-to-end checks in `monet-plots/specs/002-metviewer-scorecard/quickstart.md`; inspect exported labels, reconcile all checkbox states with actual evidence, and record failures or unavailable checks.
- [x] T013 [US1/US2] Add a METviewer-style table renderer and tests in `monet-plots/src/monet_plots/plots/scorecard.py` and `monet-plots/tests/plots/test_scorecard.py` for merged row/column headers, exact default colors and threshold-specific triangle symbols, model/date title lines, and the legend.
- [x] T014 Update the example to match the reference's dense 65-row by 24-data-column arrangement, render PNG/PDF, and visually inspect table proportions, labels, empty cells, legend and symbol tiers.

- [x] T015 [US1/US2] Generalize METviewer table rendering to zero or arbitrary row/column grouping levels; add depth-combination coverage, update API/spec documentation, and verify the focused scorecard suite.

## Dependencies and strategy

T001 precedes all implementation. T002 → T003 → T004 → T005 → T009; T006 → T007 → T008; T010 requires T003, T005 and T008; T011 requires T007; T012 requires all preceding tasks. The stats test task T006 can proceed independently of plot work; do not concurrently edit shared files. The smallest useful plotting increment is US1 with its tests. Each task checkbox changes only after its relevant checks pass.

## Requirement coverage

FR-001/002: T002–T003; FR-003/004/005: T004–T005, T006–T008; FR-006/007: T006–T008, T011; FR-008: T005, T010; FR-009: T009; FR-010: T010–T012. SC-001: T002–T003; SC-002: T004–T005, T010; SC-003: T006–T008; SC-004: T009–T012. FR-012: T015; FR-013: T016.
- [x] T016 [US2] Improve the significance legend for readability and add rendered examples with two- and three-level hierarchy variants; visually inspect every PNG/PDF export.
- [x] T017 [US2] Treat missing significance strength on an otherwise available significant interval as unavailable rather than nonsignificant; add regression coverage and verify both focused packages.
