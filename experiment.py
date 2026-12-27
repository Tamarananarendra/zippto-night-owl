"""
Step 4: Experiment readout - free night delivery vs control.

Unit of analysis = the ASSIGNED USER (everyone in experiment_assignment.csv,
including people who never ordered). This is "intention to treat": it avoids
bias from only looking at people who happened to order.

Needs: output/orders_clean.csv (from clean.py) and the original data files.
Writes: output/randomisation_checks.csv, output/experiment_summary.csv,
        output/experiment_weekly.csv
Run:    python experiment.py          (needs scipy:  python -m pip install scipy)
"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

D = "data" if os.path.exists("data/orders.csv") else "."
OUT = "output"
LAUNCH = pd.Timestamp("2026-09-28")
rng = np.random.default_rng(42)           # fixed seed so results repeat exactly
N_BOOT = 2000

cost = json.load(open(f"{D}/cost_sheet.json"))
GM, PACK = cost["gross_margin_on_goods"], cost["packaging_cost_per_order"]
rider = pd.read_csv(f"{D}/cost_rider_by_hour.csv").set_index("hour")["rider_cost_per_order"]

orders = pd.read_csv(f"{OUT}/orders_clean.csv", parse_dates=["order_time_ist"])
exp = pd.read_csv(f"{D}/experiment_assignment.csv")
cust = pd.read_csv(f"{D}/customers.csv", parse_dates=["signup_date"])

# Margin per order BEFORE the fixed night-store cost (that cost is the same
# whichever group a customer is in, so it cannot be an effect of free delivery).
orders["var_margin"] = (GM * (orders["gmv"] - orders["discount"]) + orders["delivery_fee"]
                        - orders["hour"].map(rider) - PACK)

# ------------------------------------------------------------ one row per user
users = exp.merge(cust[["customer_id", "city", "signup_date"]], on="customer_id", how="left")
users["tenure_days"] = (LAUNCH - users["signup_date"]).dt.days

pre = orders[~orders["since_launch"]].groupby("customer_id").agg(pre_orders=("gmv", "size"), pre_gmv=("gmv", "sum"))
post = orders[orders["since_launch"]]
night = post[post["is_night"]].groupby("customer_id").agg(
    night_orders=("gmv", "size"), night_gmv=("gmv", "sum"), night_margin=("var_margin", "sum"))
day = post[~post["is_night"]].groupby("customer_id").agg(day_orders=("gmv", "size"))
users = users.merge(pre, on="customer_id", how="left").merge(night, on="customer_id", how="left") \
             .merge(day, on="customer_id", how="left")
for c in ["pre_orders", "pre_gmv", "night_orders", "night_gmv", "night_margin", "day_orders"]:
    users[c] = users[c].fillna(0.0)
users["pre_aov"] = np.where(users["pre_orders"] > 0, users["pre_gmv"] / users["pre_orders"].replace(0, np.nan), np.nan)
users["converted"] = (users["night_orders"] > 0).astype(float)

T = users[users["experiment_group"] == "free_delivery"].reset_index(drop=True)
C = users[users["experiment_group"] == "control"].reset_index(drop=True)
print(f"Assigned users: control {len(C):,}, free_delivery {len(T):,}")

# ================================================================ 1. RANDOMISATION
print("\n=== 1. Was the split really random? (we want p-values NOT tiny) ===")
checks = []


def check(name, p, note):
    checks.append({"check": name, "p_value": round(p, 4), "reading": "OK" if p > 0.05 else "LOOK CLOSER", "note": note})
    print(f"- {name}: p = {p:.4f}  ({'OK' if p > 0.05 else 'LOOK CLOSER'})  {note}")


n_c, n_t = len(C), len(T)
check("Group sizes vs 50/50 (sample-ratio check)", stats.chisquare([n_c, n_t]).pvalue,
      f"{n_c:,} vs {n_t:,}")
tab = pd.crosstab(users["city"], users["experiment_group"])
check("City mix", stats.chi2_contingency(tab)[1], "same share of each city in both groups?")
check("Customer tenure (days since signup)", stats.ttest_ind(T["tenure_days"], C["tenure_days"], equal_var=False).pvalue,
      f"means {T.tenure_days.mean():.1f} vs {C.tenure_days.mean():.1f}")
check("Orders per user BEFORE launch", stats.ttest_ind(T["pre_orders"], C["pre_orders"], equal_var=False).pvalue,
      f"means {T.pre_orders.mean():.3f} vs {C.pre_orders.mean():.3f}")
check("Order value BEFORE launch", stats.ttest_ind(T["pre_aov"].dropna(), C["pre_aov"].dropna(), equal_var=False).pvalue,
      f"means {T.pre_aov.mean():.1f} vs {C.pre_aov.mean():.1f}")
pd.DataFrame(checks).to_csv(f"{OUT}/randomisation_checks.csv", index=False)

# ================================================================ helpers
Z = stats.norm.ppf(0.975)


def boot_means(x, idx):
    return x[idx].mean(axis=1)


def per_user_metric(name, col, scale=1.0):
    """Metric that is an average per assigned user (e.g. night orders per user)."""
    xt, xc = T[col].to_numpy() * scale, C[col].to_numpy() * scale
    mt, mc = xt.mean(), xc.mean()
    diff = mt - mc
    se = np.sqrt(xt.var(ddof=1) / len(xt) + xc.var(ddof=1) / len(xc))
    p = 2 * (1 - stats.norm.cdf(abs(diff / se)))
    bt = np.array([xt[rng.integers(0, len(xt), len(xt))].mean() for _ in range(N_BOOT)])
    bc = np.array([xc[rng.integers(0, len(xc), len(xc))].mean() for _ in range(N_BOOT)])
    rel = bt / bc - 1
    return {"metric": name, "control": mc, "free_delivery": mt, "difference": diff,
            "diff_ci_low": diff - Z * se, "diff_ci_high": diff + Z * se,
            "lift_pct": 100 * (mt / mc - 1),
            "lift_ci_low": 100 * np.percentile(rel, 2.5), "lift_ci_high": 100 * np.percentile(rel, 97.5),
            "p_value": p}


def per_order_metric(name, num_col, den_col):
    """Ratio metric among orders (e.g. average night order value). Bootstrap over USERS,
    because one user's orders are not independent of each other."""
    def one(g):
        return g[num_col].to_numpy(), g[den_col].to_numpy()
    (nt, dt), (nc, dc) = one(T), one(C)
    mt, mc = nt.sum() / dt.sum(), nc.sum() / dc.sum()
    diffs, rels = [], []
    for _ in range(N_BOOT):
        i, j = rng.integers(0, len(nt), len(nt)), rng.integers(0, len(nc), len(nc))
        a, b = nt[i].sum() / dt[i].sum(), nc[j].sum() / dc[j].sum()
        diffs.append(a - b)
        rels.append(a / b - 1)
    diffs = np.array(diffs)
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"metric": name, "control": mc, "free_delivery": mt, "difference": mt - mc,
            "diff_ci_low": np.percentile(diffs, 2.5), "diff_ci_high": np.percentile(diffs, 97.5),
            "lift_pct": 100 * (mt / mc - 1),
            "lift_ci_low": 100 * np.percentile(rels, 2.5), "lift_ci_high": 100 * np.percentile(rels, 97.5),
            "p_value": p}


# ================================================================ 2. EFFECTS
print("\n=== 2. Effect of free night delivery (since launch, per assigned user unless stated) ===")
rows = []
rows.append(per_user_metric("Conversion: % of users with a night order", "converted", 100))
rows.append(per_user_metric("Frequency: night orders per assigned user", "night_orders"))
rows.append(per_order_metric("AOV: GMV per night order (Rs)", "night_gmv", "night_orders"))
rows.append(per_order_metric("Margin per night order, before store cost (Rs)", "night_margin", "night_orders"))
rows.append(per_user_metric("Margin per assigned user, before store cost (Rs)", "night_margin"))
rows.append(per_user_metric("Day orders per assigned user (spill-over check)", "day_orders"))
summary = pd.DataFrame(rows)
summary.to_csv(f"{OUT}/experiment_summary.csv", index=False)
pd.set_option("display.width", 250)
show = summary.copy()
for c in show.columns[1:]:
    show[c] = show[c].map(lambda v: f"{v:.4f}" if abs(v) < 1 else f"{v:,.2f}")
print(show.to_string(index=False))

# Total money view: what did the experiment cost / earn at the group level?
inc_users = len(T)
inc_margin = T["night_margin"].sum() - C["night_margin"].sum() * len(T) / len(C)
print(f"\nVariable margin from night orders (before store cost), scaled to equal group sizes:")
print(f"  free_delivery group: Rs {T['night_margin'].sum():,.0f}  |  control group scaled to same size: "
      f"Rs {C['night_margin'].sum() * len(T) / len(C):,.0f}")
print(f"  => free delivery changes night margin by Rs {inc_margin:,.0f} over {len(T):,} users "
      f"(Rs {inc_margin / len(T):.2f} per assigned user)")
fixed = cost["night_store_cost_per_store_per_night_inr"] * 16 * 56
print(f"  (Fixed night store cost for the whole business: Rs {fixed:,.0f}. It does not depend on the group.)")

# ================================================================ 3. NOVELTY
print("\n=== 3. Does the effect fade? Night orders per assigned user, week by week ===")
wk = post[post["is_night"]].groupby(["customer_id", "week"]).size().rename("n").reset_index()
weekly = []
for w in range(9, 17):
    rec = {"week": w}
    vals = {}
    for g, grp in [("control", C), ("free_delivery", T)]:
        s = wk[(wk["week"] == w)].merge(grp[["customer_id"]], on="customer_id").set_index("customer_id")["n"]
        x = np.zeros(len(grp)); x[: len(s)] = s.values            # users with no order count as 0
        vals[g] = x
    xt, xc = vals["free_delivery"], vals["control"]
    mt, mc = xt.mean(), xc.mean()
    vt, vc = xt.var(ddof=1) / len(xt), xc.var(ddof=1) / len(xc)
    rel_se = (mt / mc) * np.sqrt(vt / mt**2 + vc / mc**2)          # delta method
    rec.update({"control_per_user": mc, "free_per_user": mt, "lift_pct": 100 * (mt / mc - 1),
                "lift_ci_low": 100 * (mt / mc - 1 - Z * rel_se), "lift_ci_high": 100 * (mt / mc - 1 + Z * rel_se)})
    weekly.append(rec)
weekly = pd.DataFrame(weekly)
weekly.to_csv(f"{OUT}/experiment_weekly.csv", index=False)
print(weekly.round(4).to_string(index=False))

sl = stats.linregress(weekly["week"], weekly["lift_pct"])
print(f"\nTrend in weekly lift: {sl.slope:+.2f} percentage points per week (p = {sl.pvalue:.3f})")
first = weekly[weekly.week <= 12]["lift_pct"].mean()
last = weekly[weekly.week >= 13]["lift_pct"].mean()
print(f"Average weekly lift, weeks 9-12: {first:.1f}%   weeks 13-16: {last:.1f}%")
if sl.pvalue > 0.05:
    print("Reading: no clear fade (or growth) - the lift looks steady across weeks.")
else:
    print("Reading: the lift changes over the weeks - " + ("it is FADING (novelty effect)." if sl.slope < 0 else "it is GROWING."))

print("\nDone. See the three experiment CSVs in output/")
