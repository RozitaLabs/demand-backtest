# Demand Backtest

Can a weekly ordering team improve on copying last week's demand? This reproducible example tests a seven-day forecast against that simple baseline across 40 consecutive order dates.

![Daily demand compared with two forecasts over the last six weeks](forecast.png)

## Results on synthetic demand

| Forecast | Mean absolute error (units/day) | Mean signed error (units/day) |
| --- | ---: | ---: |
| Same weekday last week | 15.66 | −0.45 |
| Trend, weekday and planned promotion | 7.46 | −0.35 |

The regression reduced average absolute error by about 52% across 280 evaluation days. Negative bias means underprediction. The simulation deliberately contains a linear trend and promotion effects, which favor this model. Actual purchasing decisions also require lead times, stock levels and shortage costs.

[Inspect every prediction](predictions.txt) · [Read the leakage test](test_forecast.py)

## Reproduce or supply your own series

Use Python 3.12 in a virtual environment and run from this directory.

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 forecast.py
```

For historical data run `python3 forecast.py --input history.txt --out review`. Provide at least 91 consecutive days for one item, with three whitespace-separated columns and no header. The first column is the day index starting at zero, followed by the planned promotion indicator (0 or 1) and nonnegative demand.

```text
0 0 52
1 0 60
2 1 91
```

The script saves a chart and a daily prediction ledger. Supply promotion plans available **before** each week began. A calendar reconstructed from completed sales can leak information. Observed sales during a stockout may understate demand.

## Backtest design

Start with 12 weeks of history. Fit ordinary least squares on an expanding window using a time trend, six weekday indicators, an intercept and the promotion flag. Forecast seven days together, clip negative predictions to zero, then advance seven days. Exclude incomplete final weeks. A test changes all future demand values and verifies that the first week's forecasts stay fixed.

AI-assisted portfolio demonstration. All included results use simulated data.
