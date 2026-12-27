"""
metrics.py - all the NUMBER logic for the dashboard (no screen code here).
app.py only draws charts using these functions, so the maths can be tested alone.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

D = "data" if os.path.exists("data/orders.csv") else "."
OUT = "output"
LAUNCH_WEEK = 9
HOUR_BANDS = {  # hour -> band label
    **{h: "Night 00-04" for h in range(0, 4)},
    **{h: "Morning 06-10" for h in range(6, 10)},
    **{h: "Midday 10-17" for h in range(10, 17)},
    **{h: "Evening 17-22" for h in range(17, 22)},
    **{h: "Late evening 22-24" for h in range(22, 24)},
}
BAND_ORDER = ["Night 00-04", "Morning 06-10", "Midday 10-17", "Evening 17-22", "Late evening 22-24"]


def ensure_clean_data() -> None:
    """If output/orders_clean.csv is missing (e.g. on a fresh deploy), build it from the raw data."""
    if not os.path.exists(f"{OUT}/orders_clean.csv"):
        subprocess.run([sys.executable, "clean.py"], check=True)


def load_orders() -> pd.DataFrame:
    """Clean delivered orders + every revenue/cost piece, one row per order."""
    ensure_clean_data()
    cost = json.load(open(f"{D}/cost_sheet.json"))
    gm, pack = cost["gross_margin_on_goods"], cost["packaging_cost_per_order"]
    store_night = cost["night_store_cost_per_store_per_night_inr"]
    rider = pd.read_csv(f"{D}/cost_rider_by_hour.csv").set_index("hour")["rider_cost_per_order"]

    df = pd.read_csv(f"{OUT}/orders_clean.csv", parse_dates=["order_time_ist"])
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["band"] = df["hour"].map(HOUR_BANDS)
    df["day_night"] = np.where(df["is_night"], "Night", "Day")
    df["promo"] = df["promo_code"].fillna("No promo")

    df["net_revenue"] = gm * (df["gmv"] - df["discount"]) + df["delivery_fee"]
    df["rider_cost"] = df["hour"].map(rider)
    df["packaging"] = pack

    # Night store cost: Rs 2,300 per night-enabled store per night, spread over the
    # orders of that store-night. Because every store-night had orders, the spread
    # adds back to exactly 16 stores x 56 nights x 2,300 = Rs 2,060,800.
    night = df["is_night"] & df["since_launch"]
    n_in_store_night = df[night].groupby(["store_id", "order_date"])["gmv"].transform("size")
    df["store_cost"] = 0.0
    df.loc[night, "store_cost"] = store_night / n_in_store_night
    df["margin"] = df["net_revenue"] - df["rider_cost"] - df["packaging"] - df["store_cost"]
    return df


def load_users() -> pd.DataFrame:
    exp = pd.read_csv(f"{D}/experiment_assignment.csv")
    cust = pd.read_csv(f"{D}/customers.csv")
    return exp.merge(cust[["customer_id", "city"]], on="customer_id")


def kpis(df: pd.DataFrame) -> dict:
    """The headline numbers for any slice of orders."""
    n = len(df)
    if n == 0:
        return {}
    per_cust = df.groupby("customer_id").size()
    return {
        "orders": n,
        "gmv": df["gmv"].sum(),
        "aov": df["gmv"].mean(),
        "margin_total": df["margin"].sum(),
        "margin_per_order": df["margin"].mean(),
        "on_time_pct": 100 * df["on_time"].mean(),
        "refund_rate_pct": 100 * df["refund_amount"].sum() / df["gmv"].sum(),
        "repeat_rate_pct": 100 * (per_cust >= 2).mean(),
        "customers": len(per_cust),
    }


def margin_build_up(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Average revenue and cost pieces per order, for each value of `by`."""
    g = df.groupby(by).agg(
        orders=("gmv", "size"), gmv=("gmv", "mean"), discount=("discount", "mean"),
        delivery_fee=("delivery_fee", "mean"), net_revenue=("net_revenue", "mean"),
        rider=("rider_cost", "mean"), packaging=("packaging", "mean"),
        store=("store_cost", "mean"), margin=("margin", "mean"),
    ).reset_index()
    return g


def weekly_experiment(orders: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    """Night orders per assigned user, by week and group (users with no order count as 0)."""
    n_users = users.groupby("experiment_group").size()
    night = orders[orders["is_night"] & orders["since_launch"]].merge(
        users[["customer_id"]], on="customer_id")
    w = night.groupby(["week", "experiment_group"]).size().rename("night_orders").reset_index()
    w["assigned_users"] = w["experiment_group"].map(n_users)
    w["per_user"] = w["night_orders"] / w["assigned_users"]
    return w
