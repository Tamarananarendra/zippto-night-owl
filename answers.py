"""
Step 3: Unit economics + the 12 business questions, answered with SQL (DuckDB).

Needs: output/orders_clean.csv (from clean.py), plus the original cost files,
stores.csv, experiment_assignment.csv and orders.csv in this folder (or data/).

Writes:
  output/answers.csv               question, answer, and the SQL that produced it
  output/margin_by_hour.csv        margin build-up for each hour of the day
  output/margin_by_city_band.csv   margin build-up by city and night/day
  output/margin_refund_sensitivity.csv   headline margin vs refund-adjusted margin

Run:   python answers.py
"""
import json
import os
import duckdb
import pandas as pd

D = "data" if os.path.exists("data/orders.csv") else "."
OUT = "output"
cost = json.load(open(f"{D}/cost_sheet.json"))
GM = cost["gross_margin_on_goods"]                          # 0.22
PACK = cost["packaging_cost_per_order"]                     # 7
STORE_NIGHT = cost["night_store_cost_per_store_per_night_inr"]   # 2300

con = duckdb.connect()
con.execute(f"CREATE VIEW clean AS SELECT * FROM read_csv_auto('{OUT}/orders_clean.csv')")
con.execute(f"CREATE VIEW rider AS SELECT * FROM read_csv_auto('{D}/cost_rider_by_hour.csv')")
con.execute(f"CREATE VIEW stores AS SELECT * FROM read_csv_auto('{D}/stores.csv')")
con.execute(f"CREATE VIEW exp AS SELECT * FROM read_csv_auto('{D}/experiment_assignment.csv')")
con.execute(f"CREATE VIEW raw AS SELECT * FROM read_csv_auto('{D}/orders.csv', all_varchar=true)")

# ---------------------------------------------------------------------------
# Building block: one row per order since launch, with every revenue/cost piece.
#   net_revenue = 22% of (gmv - discount) + delivery_fee      (from cost_sheet.json)
#   rider cost  = by hour of order
#   packaging   = 7 per order
#   store cost  = added per store-night (see store_night_cost below), NOT per order,
#                 so store-nights with zero orders are still charged.
# ---------------------------------------------------------------------------
con.execute(f"""
CREATE VIEW o AS
SELECT c.*,
       {GM} * (c.gmv - c.discount) + c.delivery_fee           AS net_revenue,
       {GM} * (c.gmv - c.discount - c.refund_amount) + c.delivery_fee AS net_revenue_refund_adj,
       r.rider_cost_per_order                                  AS rider_cost,
       {PACK}                                                  AS packaging
FROM clean c JOIN rider r ON c.hour = r.hour
""")

# Number of nights since launch (28 Sep to the last order date, inclusive)
con.execute(f"""
CREATE VIEW nights AS
SELECT DATEDIFF('day', DATE '2026-09-28', MAX(order_date)) + 1 AS n_nights FROM clean
""")

# Total night store cost per city = 2300 x night-enabled stores x nights
# (every night-enabled store pays every night, whether or not it got orders)
con.execute(f"""
CREATE VIEW store_night_cost AS
SELECT s.city, COUNT(*) AS night_stores, n.n_nights,
       COUNT(*) * n.n_nights * {STORE_NIGHT} AS total_store_cost
FROM stores s, nights n WHERE s.night_enabled
GROUP BY s.city, n.n_nights
""")

# Per city and band (Night/Day), since launch: all the pieces in one table
con.execute("""
CREATE VIEW city_band AS
SELECT o.city,
       CASE WHEN o.is_night THEN 'Night' ELSE 'Day' END AS band,
       COUNT(*)                          AS orders,
       SUM(o.gmv)                        AS gmv,
       SUM(o.discount)                   AS discount,
       SUM(o.delivery_fee)               AS delivery_fees,
       SUM(o.net_revenue)                AS net_revenue,
       SUM(o.net_revenue_refund_adj)     AS net_revenue_refund_adj,
       SUM(o.rider_cost)                 AS rider_cost,
       SUM(o.packaging)                  AS packaging,
       CASE WHEN o.is_night THEN MAX(sc.total_store_cost) ELSE 0 END AS store_cost
FROM o JOIN store_night_cost sc ON o.city = sc.city
WHERE o.since_launch
GROUP BY o.city, o.is_night
""")

answers = []


def ask(num, question, sql, fmt=None):
    df = con.execute(sql).df()
    print(f"\nQ{num}. {question}")
    print(df.to_string(index=False))
    answers.append({"q": num, "question": question,
                    "answer": df.to_string(index=False), "sql": " ".join(sql.split())})
    return df


# ------------------------------------------------------------------ the 12 questions
ask(1, "Delivered orders after cleaning (all 16 weeks)",
    "SELECT COUNT(*) AS delivered_orders FROM clean")

ask(2, "Net GMV (GMV - refunds) by city since launch, ranked",
    """SELECT RANK() OVER (ORDER BY SUM(gmv - refund_amount) DESC) AS rank, city,
              ROUND(SUM(gmv - refund_amount), 2) AS net_gmv
       FROM clean WHERE since_launch GROUP BY city ORDER BY net_gmv DESC""")

ask(3, "Share of orders since launch that are night orders (%)",
    """SELECT ROUND(100.0 * SUM(CASE WHEN is_night THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_share_pct
       FROM clean WHERE since_launch""")

ask(4, "Average order value (GMV), night vs day, since launch",
    """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS band, ROUND(AVG(gmv), 2) AS aov
       FROM clean WHERE since_launch GROUP BY band ORDER BY band DESC""")

ask(5, "On-time % (delivered within promised minutes), night vs day, since launch",
    """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS band,
              ROUND(100.0 * AVG(CASE WHEN on_time THEN 1 ELSE 0 END), 2) AS on_time_pct
       FROM clean WHERE since_launch GROUP BY band ORDER BY band DESC""")

q6 = ask(6, "Contribution margin per order, night vs day, since launch (INR)",
    """SELECT band, SUM(orders) AS orders,
              ROUND(SUM(net_revenue - rider_cost - packaging - store_cost) / SUM(orders), 2) AS margin_per_order,
              ROUND(SUM(net_revenue) / SUM(orders), 2)  AS net_revenue_per_order,
              ROUND(SUM(rider_cost) / SUM(orders), 2)   AS rider_per_order,
              ROUND(SUM(packaging) / SUM(orders), 2)    AS packaging_per_order,
              ROUND(SUM(store_cost) / SUM(orders), 2)   AS store_cost_per_order
       FROM city_band GROUP BY band ORDER BY band DESC""")

ask(7, "City with the most negative contribution margin per NIGHT order",
    """SELECT city, orders,
              ROUND((net_revenue - rider_cost - packaging - store_cost) / orders, 2) AS margin_per_night_order
       FROM city_band WHERE band = 'Night' ORDER BY margin_per_night_order ASC""")

ask(8, "Night repeat rate: % of night customers (since launch) with 2+ night orders",
    """WITH n AS (SELECT customer_id, COUNT(*) AS k FROM clean WHERE since_launch AND is_night GROUP BY customer_id)
       SELECT COUNT(*) AS night_customers, SUM(CASE WHEN k >= 2 THEN 1 ELSE 0 END) AS repeaters,
              ROUND(100.0 * SUM(CASE WHEN k >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct
       FROM n""")

ask(9, "Refund rate (refunded GMV as % of GMV), night vs day, since launch",
    """SELECT CASE WHEN is_night THEN 'Night' ELSE 'Day' END AS band,
              ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct
       FROM clean WHERE since_launch GROUP BY band ORDER BY band DESC""")

ask(10, "Duplicate order rows removed (counted in clean.py; see data_quality_log.csv)",
    "SELECT rows_affected AS duplicate_rows_removed FROM read_csv_auto('output/data_quality_log.csv') WHERE issue LIKE 'Duplicate%'")

ask(11, "Raw rows with timestamps in UTC",
    "SELECT COUNT(*) AS utc_raw_rows FROM raw WHERE created_at LIKE '%Z'")

ask(12, "Experiment: night orders per assigned user since launch, by group, and % lift",
    """WITH users AS (SELECT experiment_group, COUNT(*) AS assigned_users FROM exp GROUP BY 1),
            n AS (SELECT experiment_group, COUNT(*) AS night_orders FROM clean
                  WHERE since_launch AND is_night GROUP BY 1),
            t AS (SELECT u.experiment_group, u.assigned_users, n.night_orders,
                         1.0 * n.night_orders / u.assigned_users AS per_user
                  FROM users u JOIN n USING (experiment_group))
       SELECT experiment_group, assigned_users, night_orders, ROUND(per_user, 4) AS night_orders_per_user,
              ROUND(100.0 * (per_user / MIN(per_user) FILTER (WHERE experiment_group = 'control') OVER () - 1), 2) AS lift_vs_control_pct
       FROM t ORDER BY experiment_group""")

pd.DataFrame(answers).to_csv(f"{OUT}/answers.csv", index=False)

# ------------------------------------------------------------------ margin build-ups (M2)
by_city_band = con.execute("""
SELECT city, band, orders,
       ROUND(gmv/orders,2) AS gmv_per_order,
       ROUND(discount/orders,2) AS discount_per_order,
       ROUND(delivery_fees/orders,2) AS fee_per_order,
       ROUND(net_revenue/orders,2) AS net_revenue_per_order,
       ROUND(rider_cost/orders,2) AS rider_per_order,
       ROUND(packaging/orders,2) AS packaging_per_order,
       ROUND(store_cost/orders,2) AS store_cost_per_order,
       ROUND((net_revenue-rider_cost-packaging-store_cost)/orders,2) AS margin_per_order,
       ROUND(net_revenue-rider_cost-packaging-store_cost,0) AS total_margin
FROM city_band ORDER BY band DESC, city""").df()
by_city_band.to_csv(f"{OUT}/margin_by_city_band.csv", index=False)
print("\n--- Margin build-up by city and band (INR per order) ---")
print(by_city_band.to_string(index=False))

by_hour = con.execute(f"""
WITH h AS (
  SELECT hour, COUNT(*) AS orders, AVG(gmv) AS gmv, AVG(net_revenue) AS net_rev,
         AVG(rider_cost) AS rider, AVG(packaging) AS pack
  FROM o WHERE since_launch GROUP BY hour),
st AS (SELECT SUM(total_store_cost) AS s FROM store_night_cost)
SELECT h.hour, h.orders, ROUND(gmv,2) AS gmv_per_order, ROUND(net_rev,2) AS net_revenue_per_order,
       ROUND(rider,2) AS rider_per_order, pack AS packaging_per_order,
       ROUND(CASE WHEN h.hour < 4 THEN st.s / (SELECT COUNT(*) FROM o WHERE since_launch AND hour < 4) ELSE 0 END, 2) AS store_cost_per_order,
       ROUND(net_rev - rider - pack - CASE WHEN h.hour < 4 THEN st.s / (SELECT COUNT(*) FROM o WHERE since_launch AND hour < 4) ELSE 0 END, 2) AS margin_per_order
FROM h, st ORDER BY h.hour""").df()
by_hour.to_csv(f"{OUT}/margin_by_hour.csv", index=False)
print("\n--- Margin build-up by hour (INR per order, since launch) ---")
print(by_hour.to_string(index=False))

sens = con.execute("""
SELECT band,
       ROUND(SUM(net_revenue - rider_cost - packaging - store_cost) / SUM(orders), 2) AS margin_headline,
       ROUND(SUM(net_revenue_refund_adj - rider_cost - packaging - store_cost) / SUM(orders), 2) AS margin_if_refunds_deducted
FROM city_band GROUP BY band ORDER BY band DESC""").df()
sens.to_csv(f"{OUT}/margin_refund_sensitivity.csv", index=False)
print("\n--- Does the refund treatment change the conclusion? ---")
print(sens.to_string(index=False))

# ------------------------------------------------------------------ cross-check
tot_night = float(con.execute("SELECT SUM(store_cost) FROM city_band WHERE band='Night'").fetchone()[0])
nstores = int(con.execute("SELECT COUNT(*) FROM stores WHERE night_enabled").fetchone()[0])
nn = con.execute("SELECT n_nights FROM nights").fetchone()[0]
assert abs(tot_night - nstores * nn * STORE_NIGHT) < 1, "store cost does not add up"
print(f"\nCheck: {nstores} night stores x {nn} nights x Rs {STORE_NIGHT:,.0f} = Rs {tot_night:,.0f}  OK")
print("\nDone. See output/answers.csv")