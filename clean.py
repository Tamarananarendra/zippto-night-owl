"""
Step 2: Clean the Zippto orders data.
Reads the ORIGINAL files (never changes them) and writes:
  output/orders_clean.csv       one row per delivered order
  output/data_quality_log.csv   every issue, rows affected, and the fix
Run:   python clean.py
"""
import os
import numpy as np
import pandas as pd

DATA = "data" if os.path.exists("data/orders.csv") else "."
OUT = "output"
os.makedirs(OUT, exist_ok=True)

LAUNCH = pd.Timestamp("2026-09-28 00:00:00")   # IST
log = []


def note(issue, rows, fix):
    log.append({"issue": issue, "rows_affected": rows, "fix": fix})
    print(f"- {issue}: {rows:,}  ->  {fix}")


# 1. LOAD
orders = pd.read_csv(f"{DATA}/orders.csv", dtype=str)
stores = pd.read_csv(f"{DATA}/stores.csv")
exp = pd.read_csv(f"{DATA}/experiment_assignment.csv")

for col in ["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]:
    orders[col] = pd.to_numeric(orders[col], errors="coerce")

raw_exact = int(orders.duplicated().sum())
print(f"Raw rows: {len(orders):,}\n")
print("Issues found:")

# 2. CITY NAMES
city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}
clean_city = orders["city"].str.strip().str.lower().map(city_map)
assert clean_city.notna().all(), "Found a city spelling that is not in city_map"
note("City spelled in non-standard ways (e.g. Bombay, BLR, 'hyderabad ')",
     int((orders["city"] != clean_city).sum()), "mapped to 4 standard city names")
orders["city"] = clean_city

# 3. TIME ZONES (rows ending in Z are UTC; IST = UTC + 5h30m)
is_utc = orders["created_at"].str.endswith("Z")
ts = pd.to_datetime(orders["created_at"].str.replace("Z", "", regex=False).str.replace("T", " ", regex=False))
orders["order_time_ist"] = ts + pd.to_timedelta(np.where(is_utc, 330, 0), unit="m")
note("Timestamps stamped in UTC (legacy_pos)", int(is_utc.sum()),
     "converted to IST by adding 5h30m (matters for the midnight window)")

# 4. DUPLICATES
same_cols = [c for c in orders.columns if c not in ("created_at", "source_system")]
before = len(orders)
orders = orders.drop_duplicates(subset=same_cols).copy()
dups_removed = before - len(orders)
note("Duplicate order rows removed (all kinds)", dups_removed,
     f"kept first copy; {raw_exact:,} were identical raw rows, the rest differed only in city spelling / time format")
assert not orders["order_id"].duplicated().any(), "Duplicate order_ids remain"

# 5. TEST ORDERS
is_test = orders["is_test"] == "True"
note("Test orders (customer C_TEST_QA, gmv = 1)", int(is_test.sum()),
     "removed (counted after duplicates were removed)")
orders = orders[~is_test].copy()

# 6. REFUNDS (negative rows with '-R' ids; link back to the original order)
refunds = orders[orders["status"] == "REFUNDED"].copy()
refunds["order_id"] = refunds["order_id"].str.replace("-R", "", regex=False)
refunds["refund_amount"] = -refunds["gmv"]
refund_by_order = refunds.groupby("order_id")["refund_amount"].sum()
note("Refunds stored as negative rows with '-R' order ids", len(refunds),
     "linked to original order; refund_amount column added; refund rows then dropped")

# 7. CANCELLED
cancelled = int((orders["status"] == "CANCELLED").sum())
note("Cancelled orders", cancelled, "excluded (analysis is on delivered orders only)")

df = orders[orders["status"] == "DELIVERED"].copy()
df["refund_amount"] = df["order_id"].map(refund_by_order).fillna(0.0)
assert refunds["order_id"].isin(df["order_id"]).all(), "A refund has no matching order"

# 8. USEFUL COLUMNS
df["hour"] = df["order_time_ist"].dt.hour
df["is_night"] = df["hour"] < 4
df["since_launch"] = df["order_time_ist"] >= LAUNCH
df["order_date"] = df["order_time_ist"].dt.date
df["week"] = ((df["order_time_ist"].dt.normalize() - pd.Timestamp("2026-08-03")).dt.days // 7) + 1
df = df.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
df = df.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
df["on_time"] = df["delivered_minutes"] <= df["promised_minutes"]

# 9. SANITY CHECKS
assert df["gmv"].gt(0).all()
assert (df["discount"] <= df["gmv"]).all()
assert df["delivered_minutes"].notna().all()
assert df["experiment_group"].notna().all()
assert not (df["is_night"] & df["since_launch"].eq(False)).any(), "Night orders before launch?"

note("FINAL clean delivered orders (all 16 weeks)", len(df), "saved to output/orders_clean.csv")

df.to_csv(f"{OUT}/orders_clean.csv", index=False)
pd.DataFrame(log).to_csv(f"{OUT}/data_quality_log.csv", index=False)

print(f"\nNight orders since launch : {int((df.is_night & df.since_launch).sum()):,}")
print(f"Orders with a refund      : {int((df.refund_amount > 0).sum()):,}")
print("\nDone. Files are in the output/ folder.")