"""Aggregate the raw Global Superstore order file to monthly sales per category.
Usage: python src/prepare_data.py path/to/Global-Superstore.csv
"""
import sys
from pathlib import Path

import pandas as pd

raw = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/Global-Superstore.csv")
df = pd.read_csv(raw, encoding="latin1")
df["Order Date"] = pd.to_datetime(df["Order Date"], format="mixed")

monthly = (df.groupby([pd.Grouper(key="Order Date", freq="MS"), "Category"])
             .agg(sales=("Sales", "sum"), quantity=("Quantity", "sum"),
                  orders=("Order ID", "nunique"), avg_discount=("Discount", "mean"))
             .reset_index()
             .rename(columns={"Order Date": "month", "Category": "category"}))
out = Path(__file__).resolve().parents[1] / "data" / "monthly_category_sales.csv"
monthly.to_csv(out, index=False)
print(f"Wrote {len(monthly)} rows to {out}")
