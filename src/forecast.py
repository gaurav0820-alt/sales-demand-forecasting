"""
Sales Demand Forecasting - Global Superstore
--------------------------------------------
Forecasts monthly sales per product category so the business can plan inventory,
staffing and marketing spend 6 months ahead.

Data:    data/monthly_category_sales.csv  (aggregated from 51,290 Global Superstore orders,
         Jan 2011 - Dec 2014; build it with src/prepare_data.py from the raw CSV)
Models:  Seasonal-naive baseline, Holt-Winters exponential smoothing, and a gradient-boosting
         model on lag / calendar features. Compared with a 6-month hold-out backtest.
Run:     python src/forecast.py
"""
from pathlib import Path
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "monthly_category_sales.csv"
OUT = ROOT / "outputs"
HORIZON = 6          # months to forecast / hold out
LAGS = [1, 2, 3, 12]


def mape(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def seasonal_naive(train: pd.Series, h: int) -> np.ndarray:
    """Same month last year, scaled by year-over-year growth of the last 12 months."""
    growth = train[-12:].sum() / train[-24:-12].sum()
    return train[-12:].values[:h] * growth


def holt_winters(train: pd.Series, h: int) -> np.ndarray:
    model = ExponentialSmoothing(np.log(train), trend="add", seasonal="add",
                                 seasonal_periods=12).fit(optimized=True)
    return np.exp(model.forecast(h)).values


def make_features(s: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.log(s)})
    for lag in LAGS:
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df["roll_3"] = df["y"].shift(1).rolling(3).mean()
    df["month"] = s.index.month
    df["t"] = np.arange(len(s))
    return df


def gbm_recursive(train: pd.Series, h: int) -> np.ndarray:
    feats = make_features(train).dropna()
    X, y = feats.drop(columns="y"), feats["y"]
    model = GradientBoostingRegressor(n_estimators=300, max_depth=2, learning_rate=0.05,
                                      subsample=0.8, random_state=42).fit(X, y)
    history = train.copy()
    preds = []
    for _ in range(h):
        nxt = history.index[-1] + pd.offsets.MonthBegin(1)
        history.loc[nxt] = np.nan
        row = make_features(history.fillna(1)).iloc[[-1]].drop(columns="y")
        # recompute lags from real/predicted values (the fillna above is only a placeholder)
        logs = np.log(history.iloc[:-1])
        for lag in LAGS:
            row[f"lag_{lag}"] = logs.iloc[-lag]
        row["roll_3"] = logs.iloc[-3:].mean()
        yhat = float(np.exp(model.predict(row)[0]))
        history.iloc[-1] = yhat
        preds.append(yhat)
    return np.array(preds)


MODELS = {"Seasonal naive": seasonal_naive, "Holt-Winters": holt_winters,
          "Gradient Boosting": gbm_recursive}


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["month"])
    results, forecasts = {}, {}
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    for ax, (cat, g) in zip(axes, df.groupby("category")):
        s = g.set_index("month")["sales"].asfreq("MS")
        train, test = s[:-HORIZON], s[-HORIZON:]

        scores = {}
        backtest = {}
        for name, fn in MODELS.items():
            pred = fn(train, HORIZON)
            backtest[name] = pred
            scores[name] = round(mape(test, pred), 2)
        # Also try a simple average of the two learned models
        ens = (backtest["Holt-Winters"] + backtest["Gradient Boosting"]) / 2
        backtest["Ensemble"] = ens
        scores["Ensemble"] = round(mape(test, ens), 2)
        best = min(scores, key=scores.get)
        results[cat] = {"mape_by_model": scores, "best_model": best}
        print(f"{cat:16s} " + " | ".join(f"{k}: {v:.1f}%" for k, v in scores.items())
              + f"  -> best: {best}")

        # Refit on all data and forecast the next 6 months with the best approach
        if best == "Ensemble":
            future = (holt_winters(s, HORIZON) + gbm_recursive(s, HORIZON)) / 2
        else:
            future = MODELS[best](s, HORIZON)
        idx = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(1), periods=HORIZON, freq="MS")
        forecasts[cat] = pd.Series(future, index=idx)

        ax.plot(s.index, s.values / 1e3, label="Actual", color="#0f172a")
        ax.plot(test.index, backtest[best] / 1e3, "--", label=f"Backtest ({best})", color="#f59e0b")
        ax.plot(idx, future / 1e3, label="6-month forecast", color="#2563eb", lw=2)
        ax.set_title(f"{cat} — backtest MAPE {scores[best]:.1f}%")
        ax.set_ylabel("Sales ($K)")
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=130)

    fc = pd.DataFrame(forecasts).round(0)
    fc.index.name = "month"
    fc.to_csv(OUT / "forecast_next_6_months.csv")
    total_mape = np.mean([r["mape_by_model"][r["best_model"]] for r in results.values()])
    results["average_best_mape"] = round(float(total_mape), 2)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nAverage backtest MAPE (best model per category): {total_mape:.1f}%")
    print(fc)


if __name__ == "__main__":
    main()
