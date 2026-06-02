# taxi-demand-forecasting
Time-series model predicting hourly taxi orders for a ride-hail service. Compares Linear Regression, Random Forest, and Gradient Boosting with engineered lag and rolling-mean features. Final test RMSE 43.13, beating the project's 48 benchmark.
# Taxi Demand Forecasting

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DustinBlancas/taxi-demand-forecasting/blob/main/taxi_demand_forecasting.ipynb)
[![Render via nbviewer](https://img.shields.io/badge/render-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/DustinBlancas/taxi-demand-forecasting/blob/main/taxi_demand_forecasting.ipynb)

> 👉 **Click a badge above to view the rendered notebook with plots, tables, and results.** GitHub's in-browser preview can be unreliable for larger notebooks; the badges always work.

---

Time-series model predicting hourly taxi order volume for **Sweet Lift Taxi**, a ride-hail service that wanted to attract more drivers during peak demand hours. The model gives dispatch the lead time to staff up before surges hit.

## Problem

Sweet Lift collected six months of taxi order history at airport pickup zones. Drivers tended to be unavailable during the busiest hours, which cost the company revenue and hurt rider experience. The goal: build a model that predicts the number of orders one hour ahead, accurately enough that staffing decisions can be made with confidence.

**Project requirement:** RMSE on the held-out test set must not exceed **48**.

## Data

- **Source:** `taxi.csv` — historical taxi orders at airports, March – August 2018
- **Raw rows:** 26,496 observations at 10-minute intervals
- **After resampling:** 4,416 hourly observations (no missing values)

## Methodology

1. **Resampling** — aggregated 10-minute order counts into hourly buckets.
2. **Feature engineering** — three feature families to capture temporal structure:
   - **Calendar:** hour of day, day of week, month
   - **Lag features:** 24 hourly lags (lag_1 … lag_24) to capture autocorrelation
   - **Rolling mean:** 24-hour rolling average (shifted by 1 hour to prevent leakage)
3. **Chronological train / validation / test split** to respect time ordering and prevent future-data leakage during tuning.
4. **Model comparison:** Linear Regression baseline, Random Forest (four configurations), and Gradient Boosting (four configurations).
5. **Final evaluation:** retrained the winning model on combined train+validation data, then evaluated once on the untouched test set.

## Results

| Model | Validation RMSE | Test RMSE |
|---|---|---|
| Linear Regression (baseline) | 34.22 | — |
| Random Forest (n=200, depth=15) | 32.39 | — |
| **Gradient Boosting (n=100, lr=0.1, depth=4)** | **31.61** | **43.13** |

**Final test RMSE: 43.13 — passes the project threshold of 48.**

Recent lag features (lag_1, lag_2, lag_3) and the 24-hour rolling mean were the strongest predictors, confirming strong autocorrelation in hourly demand. Hour-of-day was the most important calendar feature, reflecting daily commute cycles. The model slightly under-predicts extreme peaks; residuals are otherwise centered at zero.

## Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `matplotlib`

## Repository

- [`taxi_demand_forecasting.ipynb`](./taxi_demand_forecasting.ipynb) — full notebook with EDA, feature engineering, model comparison, and results
