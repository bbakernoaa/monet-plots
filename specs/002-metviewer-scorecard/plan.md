# Hierarchical scorecard implementation plan

**Date**: 2026-11-30 | **Spec**: [spec.md](spec.md) | **Branch**: existing checkout; no branch created

## Summary

Extend monet-stats' paired bootstrap to provide a documented comparison result and extend monet-plots to render nested row and column paths and directional significance. Keep the libraries independently usable; exchange ordinary tabular data. The cross-repository integration example joins the two capabilities.

## Technical context

Python libraries using xarray/NumPy/Dask for statistics and pandas/Matplotlib for plots; pytest for verification. No new storage or mandatory inter-package dependency. Preserve lazy xarray execution and existing public calls. The existing bootstrap uses shared overlapping blocks, a common finite triplet mask and seed. It currently emits `difference`, `lower`, `upper`, and `paired_count`. Plotting currently accepts a single parent on each axis and Boolean flags.

## Constitution check

No `.specify/memory/constitution.md` or extension hooks present in monet-plots. No constitution gates to apply. Rechecked after design; no additional gates identified.

## Project structure and implementation slices

1. **Statistics contract and safety** — `monet-stats/src/monet_stats/uncertainty.py`, accessor, `tests/test_uncertainty.py`: extend paired bootstrap additively; preserve original fields and defaults. Provide direction-adjusted effect and its interval, metadata and availability status per [contract](contracts/comparison.md). Verify common masks, aligned coordinates, seeded resampling, insufficient observations and degenerate output; retain lazy execution and existing tests. Target-oriented metrics must transform each model's score before taking the difference in every resample.
2. **Hierarchy and cells** — `monet-plots/src/monet_plots/plots/scorecard.py`, `tests/plots/test_scorecard.py`: accept ordered lists of grouping fields and construct complete path keys; preserve existing string arguments and rendering. Render parent spans using full prefixes, independently on both axes. Reject duplicate complete keys. Test repeated children, sparse and irregular trees, order, and three-by-two levels.
3. **Comparison presentation** — same plot and tests: accept explicit direction-adjusted effect, interval bounds and status, or external equivalent; classify according to the contract, draw independent text/symbols and missing states, and build a legible legend. Test target metrics, all states, mixed metrics, missing direction, zero-touching intervals, numeric and symbol display and exports. Preserve legacy `sig_col` behavior.
4. **Integration and guidance** — `examples/plot_grouped_scorecard.py` or a new example, plotting docs and statistics docs/tests: create reproducible multi-group synthetic observations and two forecasts, compute results with monet-stats, convert to a long table and render. Keep monet-stats optional in the plotting package. Verify expected cells and output files and document assumptions, block dependence, simultaneous-comparison limitations and no claim of exact METviewer equivalence.

## Validation

Use the relevant existing test environments and commands in [quickstart](quickstart.md), then exercise the full integration example. If dependencies cannot be installed, explicitly report not-run checks. Do not mark a result significant without a valid interval and declared direction. Inspect large exported figures for label collisions. Exact minimum-sample and degenerate policy is defined in the contract as a conservative eligibility rule, not a scientific guarantee of adequate power.

## Review focus

- Repeated inner labels under different parents remain distinct.
- Common valid triplets and irregular time gaps do not silently become independent cases.
- Target-score intervals use transformed per-model scores on each shared resample.
- Missing significance is distinct from a valid interval spanning zero.
- Existing simple plots and old Boolean flags retain their behavior.
