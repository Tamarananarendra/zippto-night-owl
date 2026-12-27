"""
Step 5: Zippto Night Owl dashboard (Streamlit + Plotly).
Run from the project folder:   python -m streamlit run app.py
"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import metrics as m

st.set_page_config(page_title="Zippto Night Owl", page_icon="🦉", layout="wide")


@st.cache_data
def get_data():
    return m.load_orders(), m.load_users()


orders, users = get_data()

# ------------------------------------------------------------------ sidebar filters
st.sidebar.title("🦉 Filters")
cities = st.sidebar.multiselect("City", sorted(orders["city"].unique()), default=sorted(orders["city"].unique()))
bands = st.sidebar.multiselect("Hour band", m.BAND_ORDER, default=m.BAND_ORDER)
weeks = st.sidebar.slider("Week (1 = 3 Aug; night launched in week 9)", 1, 16, (9, 16))
groups = st.sidebar.multiselect("Experiment group", ["control", "free_delivery"], default=["control", "free_delivery"])
st.sidebar.caption("Default = since launch (weeks 9-16), everything selected.")

df = orders[
    orders["city"].isin(cities) & orders["band"].isin(bands)
    & orders["week"].between(*weeks) & orders["experiment_group"].isin(groups)
]

st.title("Zippto Night Owl: are late-night orders making or losing money?")
if df.empty:
    st.warning("No orders match these filters. Widen the filters on the left.")
    st.stop()

k = m.kpis(df)
st.caption(
    "Margin per order = 22% of (GMV - discount) + delivery fee, minus rider cost (by hour), "
    "Rs 7 packaging and, for night orders, their share of the Rs 2,300 night-store cost. "
    "Refunds are linked to the original order's time."
)

tab_over, tab_unit, tab_exp, tab_drill, tab_dq = st.tabs(
    ["Overview", "Unit economics", "Experiment", "Drill-down", "Data quality"])

# ================================================================== OVERVIEW
with tab_over:
    a, b, c, d = st.columns(4)
    a.metric("Orders", f"{k['orders']:,}")
    b.metric("GMV", f"Rs {k['gmv'] / 1e6:,.2f}M")
    c.metric("Average order value", f"Rs {k['aov']:,.2f}")
    d.metric("Margin per order", f"Rs {k['margin_per_order']:,.2f}")
    e, f, g, h = st.columns(4)
    e.metric("Total margin", f"Rs {k['margin_total'] / 1e5:,.2f} lakh")
    f.metric("Repeat rate (2+ orders)", f"{k['repeat_rate_pct']:.1f}%",
             help="Of customers with an order in this selection, % with 2 or more. "
                  "With Hour band = Night only and weeks 9-16 this is the night repeat rate.")
    g.metric("On-time %", f"{k['on_time_pct']:.1f}%")
    h.metric("Refund rate", f"{k['refund_rate_pct']:.2f}%", help="Refunded GMV as % of GMV")

    hr = df.groupby("hour").agg(orders=("gmv", "size"), margin=("margin", "mean")).reset_index()
    hr["period"] = hr["hour"].map(lambda x: "Night" if x < 4 else "Day")
    colors = {"Night": "#3b4cc0", "Day": "#f2a33a"}
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(hr, x="hour", y="orders", color="period", color_discrete_map=colors,
                           title="Orders by hour of day (IST)"), width="stretch")
    fig = px.bar(hr, x="hour", y="margin", color="period", color_discrete_map=colors,
                 title="Margin per order by hour (Rs)")
    fig.add_hline(y=0, line_dash="dot")
    c2.plotly_chart(fig, width="stretch")

    wk = df.groupby(["week", "day_night"]).agg(orders=("gmv", "size"), margin=("margin", "mean")).reset_index()
    c3, c4 = st.columns(2)
    c3.plotly_chart(px.line(wk, x="week", y="orders", color="day_night", markers=True,
                            color_discrete_map={"Night": "#3b4cc0", "Day": "#f2a33a"},
                            title="Orders per week"), width="stretch")
    fig = px.line(wk, x="week", y="margin", color="day_night", markers=True,
                  color_discrete_map={"Night": "#3b4cc0", "Day": "#f2a33a"},
                  title="Margin per order per week (Rs)")
    fig.add_hline(y=0, line_dash="dot")
    c4.plotly_chart(fig, width="stretch")

# ================================================================== UNIT ECONOMICS
with tab_unit:
    st.subheader("Where does each order's money go? (Rs per order)")
    bu = m.margin_build_up(df, "day_night")
    st.dataframe(bu.round(2), width="stretch", hide_index=True)

    wf = go.Figure()
    for i, (_, row) in enumerate(bu.iterrows()):
        wf.add_trace(go.Waterfall(
            name=row["day_night"], x=["Net revenue", "Rider", "Packaging", "Night store", "Margin"],
            measure=["absolute", "relative", "relative", "relative", "total"],
            y=[row["net_revenue"], -row["rider"], -row["packaging"], -row["store"], row["margin"]],
            visible=(i == 0)))
    buttons = [dict(label=r, method="update", args=[{"visible": [j == i for j in range(len(bu))]}])
               for i, r in enumerate(bu["day_night"])]
    wf.update_layout(title="Margin build-up per order", updatemenus=[dict(buttons=buttons, x=0, y=1.15)])
    st.plotly_chart(wf, width="stretch")

    cb = m.margin_build_up(df, ["city", "day_night"])
    st.plotly_chart(px.bar(cb, x="city", y="margin", color="day_night", barmode="group",
                           color_discrete_map={"Night": "#3b4cc0", "Day": "#f2a33a"},
                           title="Margin per order by city (Rs)"), width="stretch")

    st.subheader("Discount and promo impact")
    pr = m.margin_build_up(df, ["day_night", "promo"])
    st.dataframe(pr.round(2), width="stretch", hide_index=True)
    st.plotly_chart(px.histogram(df.sample(min(len(df), 60000), random_state=1), x="margin", color="day_night",
                                 nbins=60, opacity=0.7, barmode="overlay",
                                 color_discrete_map={"Night": "#3b4cc0", "Day": "#f2a33a"},
                                 title="Distribution of margin per order (Rs)"), width="stretch")

# ================================================================== EXPERIMENT
with tab_exp:
    st.subheader("Free night delivery vs control")
    st.caption("Uses the City and Week filters. Per ASSIGNED user, so people who never ordered count as zero.")
    u = users[users["city"].isin(cities)]
    ow = orders[orders["city"].isin(cities) & orders["week"].between(max(weeks[0], 9), max(weeks[1], 9))]
    wkx = m.weekly_experiment(ow, u)
    if wkx.empty:
        st.info("Pick weeks 9-16 to see the experiment (it started at launch).")
    else:
        st.plotly_chart(px.line(wkx, x="week", y="per_user", color="experiment_group", markers=True,
                                title="Night orders per assigned user, by week"), width="stretch")
    if os.path.exists("output/experiment_summary.csv"):
        st.markdown("**Full-period result (all cities, since launch)** - from experiment.py")
        st.dataframe(pd.read_csv("output/experiment_summary.csv").round(4), width="stretch", hide_index=True)
        st.markdown("**Was the split random?**")
        st.dataframe(pd.read_csv("output/randomisation_checks.csv"), width="stretch", hide_index=True)

# ================================================================== DRILL-DOWN
with tab_drill:
    st.subheader("Drill down: city -> store -> day")
    cityt = m.margin_build_up(df, "city")[["city", "orders", "gmv", "net_revenue", "margin"]].round(2)
    st.markdown("**1. Cities** (uses all filters)")
    st.dataframe(cityt, width="stretch", hide_index=True)
    pick_city = st.selectbox("2. Choose a city to see its stores", sorted(df["city"].unique()))
    sc = df[df["city"] == pick_city]
    stt = sc.groupby(["store_id", "night_enabled"]).agg(
        orders=("gmv", "size"), margin_per_order=("margin", "mean"), total_margin=("margin", "sum"),
        on_time_pct=("on_time", lambda s: 100 * s.mean())).reset_index().round(2)
    st.dataframe(stt, width="stretch", hide_index=True)
    pick_store = st.selectbox("3. Choose a store to see day by day", sorted(sc["store_id"].unique()))
    sd = sc[sc["store_id"] == pick_store].groupby(["order_date", "day_night"]).agg(
        orders=("gmv", "size"), margin=("margin", "sum")).reset_index()
    st.plotly_chart(px.bar(sd, x="order_date", y="margin", color="day_night", title=f"{pick_store}: margin per day (Rs)",
                           color_discrete_map={"Night": "#3b4cc0", "Day": "#f2a33a"}), width="stretch")
    st.download_button("Download this selection by hour (CSV)",
                       df.groupby(["city", "hour"]).agg(orders=("gmv", "size"), gmv=("gmv", "sum"),
                                                        margin=("margin", "sum")).reset_index().to_csv(index=False),
                       file_name="zippto_selection_by_hour.csv")

# ================================================================== DATA QUALITY
with tab_dq:
    st.subheader("What we fixed before analysing")
    if os.path.exists("output/data_quality_log.csv"):
        st.dataframe(pd.read_csv("output/data_quality_log.csv"), width="stretch", hide_index=True)
