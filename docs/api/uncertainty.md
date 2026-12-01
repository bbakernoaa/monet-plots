
## Paired model comparison

`paired_block_bootstrap(obs, forecast, control, ...)` aligns coordinates and resamples shared initialization-date blocks using common finite observation/forecast/control triplets. Its raw `difference`, `lower`, and `upper` fields retain forecast-minus-control score semantics. The result also includes each model's score, loss-space effect and bounds, paired and valid-resample counts, availability reason, and `significance_strength`.

`direction` accepts `lower`, `higher`, or `target`; target comparisons transform each model's score to its distance from the requested target on every shared resample. Negative loss difference favors the forecast. `status` is `available` only when the minimum pair count, two valid resamples, finite scores, and finite interval bounds are present. This computational minimum does not establish scientific power. Select `block_size` to represent temporal dependence.

`significance_strength` is a 0–1 bootstrap directional-support measure for visualization. It is not a calibrated p-value, and the percentile interval has no multiple-comparison correction. monet-plots can accept this output without taking a monet-stats dependency.
