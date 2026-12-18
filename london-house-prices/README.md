# London House Price Prediction

## Summary

I built a regression model that predicts the sale price of London homes from their size, type, tenure, energy rating, sale date and location. The final model is a tuned random forest trained on log price.

On held-out sales, the typical (median) error is about **£45.5k** and the average error is about **£144k**. R² is **0.49**. Most of the squared error comes from a tiny number of very expensive sales (see "Error analysis"), so the median error is the fairer number for an ordinary house, and R² should be read with care.

## Dataset

- About 266k London property sales, 1995 to 2023, one row per sale (`train (1).csv`).
- Columns: price (target), latitude, longitude, outcode, postcode, full address, tenure, property type, bedrooms, bathrooms, living rooms, floor area (sq m), current energy rating, sale month, sale year.
- Source: the London House Prediction competition on Kaggle.

## Approach

1. Inspect the data (shape, dtypes, missing values, skew, correlations).
2. Make cleaning decisions from evidence (below).
3. Split into train and test **before** fitting anything.
4. Build a baseline (a model that always predicts the mean price).
5. Build one preprocessing pipeline, then add improvements one at a time and record each result.
6. Compare models with cross-validation, tune the best one, and evaluate on the test set once.

## Cleaning decisions

| Decision | Reason |
|---|---|
| Dropped `ID`, full address, postcode, country | ID is a counter that tracks sale year; address and postcode are too fine-grained to learn from, and outcode carries the main location information; country has one value |
| Kept `outcode` | Coarser version of postcode, with enough rows per value to be useful |
| Removed 628 exact duplicate rows (about 0.2%) | Dropped ID first, because a unique ID makes every row look different |
| Logged the target price | Price is heavily right-skewed |
| Kept the top 1% of prices | I could not show those rows were wrong. Removing them would make the test easier and unnecessarily biased towards average prices, so I report the effect separately instead |
| Treated bathrooms = 9 as missing and added a flag | The same value of 9 appears in bathrooms, bedrooms and living rooms, which suggests a cap and not real counts |

## What the exploration found

- **Missing values are linked.** Energy rating is missing for about 21% of rows, bathrooms about 18%, living rooms about 14%, bedrooms about 9% and floor area about 5%. 4,202 rows are missing all five at once, far more than chance would produce. The cause is unknown. I added missing-value flags so the model can use the pattern.
- **Energy rating gaps are not tied to price.** Median price is similar with and without a rating (about £387k vs £378k). The share of missing ratings is steady at about 21-23% across most years, with a rise in 2012-2014.
- **Floor area is the strongest numeric signal** besides sale year, and it correlates strongly with bedrooms and bathrooms.
- **Tenure and property type** shift median price only slightly compared with how widely prices spread inside each group. Freehold is a little higher. I left the 19 property-type labels unmerged.
- **Location matters most**, which is why I added a distance-from-central-London feature.

## Pipeline

```
raw data
  -> clean rows (missing flags, bathrooms = 9 -> missing)       [FunctionTransformer]
  -> london_distance (km from central London)                    [custom transformer class]
  -> ColumnTransformer
       rooms: median-impute floor area, then KNN-impute room counts
       energy rating: ordinal A-G, missing as its own value
       tenure / property type: impute + ordinal encode
       outcode: target encoding (fit on training rows only)
       numeric: pass through
  -> RandomForestRegressor
wrapped in TransformedTargetRegressor (log1p / expm1)
```

Everything that learns from data sits inside the pipeline, so cross-validation and the test set never leak into the imputers or encoders.

## Results

### Final model (test set, after duplicate removal)

| Model | RMSE | MAE | MedAE | R² |
|---|---|---|---|---|
| **Tuned random forest** | £894,096 | £144,054 | £45,504 | 0.489 |

Best settings from the randomised search: `max_depth=25`, `max_features=0.5`, `max_samples=0.7`, `min_samples_leaf=2`, `n_estimators=120`.

On this test set the standard deviation of price is about £1,250,827, and a model that always predicts the mean has an RMSE close to that figure. The tuned forest's RMSE is roughly 29% lower.

### Cross-validation

5-fold cross-validation on the training set, scored by MAE in pounds.

| Model | CV MAE (mean ± std across folds) |
|---|---|
| Random forest | £153,477 ± £3,395 |
| HistGradientBoosting | £161,917 ± £2,612 |

Random forest had the lower error in all five folds, by £6.6k to £9.5k (about £8.4k on average). That gap is more than twice the fold-to-fold spread, so it is unlikely to be noise. I tuned the random forest.

### What I tried, in order

Steps 0-6 were measured **before** I fixed the duplicate removal, so their test set differs slightly from the final row. Compare them with each other, not with the final row.

| # | Change | RMSE | MAE | MedAE | R² | Outcome |
|---|---|---|---|---|---|---|
| 0 | Baseline: always predict the mean | 1,182,928 | n/a | n/a | 0 | The floor every model has to beat |
| 1 | Ridge + encoder + log target | 996,077 | n/a | n/a | n/a | Weak, linear model |
| 2 | HistGradientBoosting, raw price | 786,245 | 178,768 | 65,908 | 0.558 | Big improvement over Ridge |
| 3 | + log target | 842,182 | 160,301 | 52,521 | 0.493 | Better for typical houses, worse on the expensive tail |
| 4 | + distance from central London | n/a | 156,724 | 51,881 | 0.517 | Small gain, kept |
| 5 | Outcode target encoding | 823,721 | 158,103 | 52,237 | 0.515 | No gain |
| 6 | Row cleaning, missing flags, KNN imputation, random forest | 812,740 | 147,532 | 46,628 | 0.528 | Small gain, but several changes at once, so I can't say which one helped |
| 7 | Cross-validation and randomised search (after the duplicate fix) | 894,096 | 144,054 | 45,504 | 0.489 | Final model. R² is lower because the new test set has a heavier tail |

Outcode target encoding gave no measurable gain when I tested it with HistGradientBoosting. I kept it in the final pipeline to show how to use it without leakage: the encoder sits inside the pipeline, so it learns from training rows only. I did not measure its effect separately in the random forest.

## Error analysis

I scored every test house, then looked at where the biggest misses were.

| Measure | Value |
|---|---|
| Median absolute percentage error | about 13% |
| Share of squared error from the 20 worst predictions | 70.8% |
| Share of squared error from the worst 1% of predictions | 95.5% |
| Share of absolute error from the 20 worst predictions | 8.8% |
| Share of absolute error from the worst 1% of predictions | 32.9% |

What this shows:

- **RMSE and R² are driven by a handful of sales.** 20 houses account for about 71% of the squared error, so the R² of 0.49 is fragile, and a different split could move it a lot. MAE and the median error describe an ordinary house better.
- **The tail does not explain everything.** The worst 1% of predictions carry about a third of the absolute error, so roughly two thirds comes from the other 99% of houses. A typical house is still off by about 13%.
- **The worst misses are very expensive sales**, with errors in the tens of millions of pounds. All of them are underpredictions, and they sit mostly in central London.
- **About half of the 20 worst misses have no floor area**, against about 5% of all rows. That fits the earlier finding that missing values cluster in unusual properties. With only 20 houses, this is a hint, not a result.

Possible reasons the biggest sales are underpredicted (not tested): a model trained on log price pulls predictions toward typical values, a tree model cannot predict a price far above the ones it has seen, and the data has no street, condition or garden detail that would explain a sale of that size.

## The outlier finding

RMSE and R² are dominated by a very small number of expensive sales (the maximum is £100M). To measure how much, I ran a side experiment: I removed every sale above the 99th percentile (about £4.3M) from both the training and the test data, and compared the scores.

| | RMSE | MAE | MedAE | R² |
|---|---|---|---|---|
| All houses | 842,182 | 160,301 | 52,521 | 0.493 |
| Below the 99th percentile | 247,521 | 116,001 | 51,616 | 0.782 |

The median error barely moved (£52.5k to £51.6k), so the error on a typical house did not change. RMSE and R² improved only because the extreme sales were gone. This is a side result, not an improvement, and the final model is trained on all houses. I used HistGradientBoostingRegressor with a log target for both rows.

## Limitations

- The data has no street, condition, garden, or exact sale date, so the very large sales are probably not predictable from it.
- The worst misses are all underpredictions of very expensive, mostly central London sales. I have not checked whether the model underpredicts across all price bands.
- I could not verify the top 1% of prices. Some may be bulk or non-market sales.
- The cause of the linked missing values is unknown.
- The test split is a random split. The file looks sorted by sale date, so a time-based split would be a stricter test.
- The dataset's documentation does not explain how it was built, so I could not confirm my theories about the energy rating.

## What I would do next

- Check whether the large sales are real, using repeated addresses across years.
- Try a time-based split.
- Try `HistGradientBoostingRegressor(loss="absolute_error")` to reduce the pull of extreme prices.
- Investigate why the missing values cluster, and why half of the worst misses have no floor area.
- Check signed error (predicted minus actual) by price band, to see whether underprediction is a general bias or only a tail problem.
- Add new columns combining floor area with the room counts, since they were closely correlated.

## How to run

```
pip install pandas numpy scikit-learn
python "house pred baseline.py"
```

The CSV is not included. Download `train (1).csv` from the Kaggle competition page and put it in the same folder as the script.
