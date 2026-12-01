# Validation guide

Use the development environment for both sibling checkouts. The statistics tests need xarray and optional Dask; the plotting tests and example need the plotting dependencies. Set MPLBACKEND=Agg for headless runs.

1. In monet-stats, run python -m pytest tests/test_uncertainty.py -q. This covers common-pair masking, alignment, repeatability, retained dimensions, custom and target metrics, shared resampling, unavailable states, and Dask laziness/chunk parity.
2. In monet-plots, run python -m pytest tests/plots/test_scorecard.py -q. This covers nested order and sparse cells, legacy flags, comparison intervals and unavailable states, display controls, and PNG/PDF export.
3. With both local packages available on PYTHONPATH, run python examples/plot_hierarchical_scorecard.py. It writes three hierarchy variants as PNG/PDF files (two-level, three-row/two-column-level, and three-row/three-column-level) plus the source .csv.
4. Confirm the example has three row levels and two column levels, an absent score cell, a finite score with unavailable significance, target-oriented Bias rows, multiple confidence tiers, and the requested confidence level. Inspect all three PNG/PDF variants for readable hierarchy labels, missing-state appearance, and the larger two-row legend.

Latest validation: monet-stats uncertainty tests passed (15); monet-plots scorecard tests passed (24); the integration example produces a 65-row by 24-column scorecard, with one structural comparison cell omitted (1,559 populated rows in the CSV). The synthetic unavailable case has one common pair.
