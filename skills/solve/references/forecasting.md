# Forecasting

`forecast` runs a rolling-origin backtest: every method predicts past periods it has not seen, and the best one is refitted on all data.
Candidates: naive, seasonal naive, drift, moving average, Theta, ETS, ARIMA, trend + Fourier regression, gradient boosting on lags,
Croston-SBA and TSB (intermittent demand), TimesFM (optional) and a median ensemble.

## Before running

- **Look at the data.** Units, gaps, duplicated dates, a last period that is still incomplete (drop it), one-off events.
- **Season**: inferred from the dates; with a bare list, set `season` (12 monthly, 7 daily, 52 weekly, 24 hourly, 4 quarterly).
- **Missing rows**: if no row means no sales, set `missing: "zero"`. The default interpolates.
- **Sales are not demand.** Stockouts hide demand; ask if the item was often sold out.
- **Horizon**: as short as the decision allows. Two seasons of history is the minimum for seasonality; three or more is better.
- **Drivers** (price, promotion, holidays) need known future values in the `future` file. Without them, a driver cannot be used.

## Reading the result

- `holdout` is the honest error. MASE < 1 beats the naive forecast; WAPE is the error as a share of volume; positive `bias` means over-forecasting.
- `low`/`high` come from backtest errors. They assume that the future behaves like the past, and they are rough when the warning says so.
- "No method beat the naive forecast" is a finding, not a failure. Report it.
- For stock decisions pass the forecast *and* its error on to `newsvendor` or `inventory`; the average alone leads to stockouts half of the time.

## TimesFM

A pretrained foundation model; it helps most with short or many series. It is off by default, for two reasons to raise with the user first:

- **Licence**: 3.0 weights are for non-commercial, non-production use only. 2.5 weights are Apache-2.0. Ask which applies.
- **Download**: weights are about 1 GB. The engine uses local copies only, unless `allow_download: true`.

Then set `"timesfm": "2.5"` or `"3.0"`. It competes in the same backtest as the others and is used only if it wins.

## Cause or prediction?

`forecast` and `predict` answer "what will happen". "What happens if we change the price?" is causal: use an experiment (`ab_test`) or
`causal_effect`, not the feature importance of a predictive model.
