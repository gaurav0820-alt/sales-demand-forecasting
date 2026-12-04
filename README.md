# 📈 Sales Demand Forecasting

Forecast monthly sales for each product category 6 months ahead, so the business can plan inventory, staffing and promotions.

**Data.** Global Superstore: 51,290 orders from 2011 to 2014 across 147 countries. Aggregated to monthly sales for Furniture, Office Supplies and Technology (`data/monthly_category_sales.csv`).

## Approach
1. **Preparation:** aggregated order-level data to monthly totals per category (`src/prepare_data.py`).
2. **Models compared:**
   - Seasonal-naive baseline (same month last year × YoY growth)
   - Holt-Winters exponential smoothing (additive trend + 12-month seasonality, on log sales)
   - Gradient Boosting on lag (1, 2, 3, 12 months), rolling-mean and calendar features, forecast recursively
   - Average of Holt-Winters and Gradient Boosting
3. **Backtesting:** trained on Jan 2011 to Jun 2014 and forecast the last 6 months, scored with MAPE.
4. **Forecast:** refit the best model on all data and forecast Jan to Jun 2015.

## Results (6-month backtest, MAPE: lower is better)
| Category | Seasonal naive | Holt-Winters | Gradient Boosting | Ensemble |
|---|---|---|---|---|
| Furniture | 9.3% | **6.7%** | 18.5% | 10.0% |
| Office Supplies | 13.1% | **11.3%** | 22.3% | 13.0% |
| Technology | 14.9% | **9.1%** | 27.3% | 14.5% |

**Average error of the best model: 9.0%.** Holt-Winters wins every category. With only 42 monthly points, a model built around trend and seasonality beats a tree model, which can't extrapolate a rising trend.

**Insight:** sales show a strong year-end peak (Sep to Dec) and a January dip every year, with steady year-over-year growth. Stock should be built up from August.

![Forecast](outputs/forecast.png)

## Run it
```bash
pip install -r requirements.txt
python src/forecast.py                         # backtest + 6-month forecast
# optional: rebuild the monthly file from the raw orders CSV
python src/prepare_data.py path/to/Global-Superstore.csv
```
Outputs: `outputs/metrics.json`, `outputs/forecast_next_6_months.csv`, `outputs/forecast.png`

**Tech:** Python, pandas, statsmodels, scikit-learn, matplotlib
