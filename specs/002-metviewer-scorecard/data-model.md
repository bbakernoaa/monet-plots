# Data model

**Axis path**: ordered tuple of labels; parent identity is its full prefix. Input order is preserved within each parent. One unique full row and column tuple identifies a cell.

**Comparison**: forecast and control score, raw forecast-minus-control difference, loss difference and loss-difference percentile bounds, common paired count, metric, direction, optional target, method, confidence level, block size, resample count, seed and availability status. Retained xarray dimensions label groups. `loss_difference < 0` favors forecast.

**Cell state**: missing comparison; significance unavailable; significant forecast improvement; significant control improvement; non-significant; direction unavailable. A zero-touching valid interval is non-significant. Missing and unavailable states never become non-significant by default.
