from html import escape
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Vantage IQ | Customer Intelligence", page_icon="🔷", layout="wide")

ROOT = Path(__file__).parent
DATA, MODELS = ROOT / "dashboard_data", ROOT / "models"
INK, MUTED, TEAL, GOLD, RUST, GREY = "#15202B", "#51606F", "#0F6B63", "#B07A1E", "#B0432F", "#B8C2CC"

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {{background:#F1F3F6; color:{INK}; font-family:'Manrope',sans-serif;}}
header[data-testid="stHeader"] {{background:transparent;}}
.block-container {{max-width:1360px; padding-top:1.8rem;}}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {{color:{INK}; font-family:'Manrope',sans-serif; letter-spacing:-.02em;}}
[data-testid="stSidebar"] {{background:linear-gradient(180deg,#0C2E2C 0%,#081C1C 100%); border-right:1px solid #1D4441;}}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] span {{color:#C9DAD7 !important;}}
.brand {{display:flex; align-items:center; gap:12px; padding:0 4px 20px; border-bottom:1px solid #1F4643;}}
.brand b {{display:block; color:#FFF; font-size:1.3rem; font-weight:800; letter-spacing:-.02em; line-height:1.2;}}
.brand small {{color:#8FB3AE; font-size:.78rem;}}
[data-testid="stSidebar"] [role="radiogroup"] {{gap:4px; width:100%;}}
[data-testid="stSidebar"] [role="radiogroup"] label {{position:relative; width:100%; margin:0; padding:11px 14px; border-radius:10px; border:1px solid transparent; transition:background .15s;}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{display:none;}}
[data-testid="stSidebar"] [role="radiogroup"] label p {{font-size:.93rem; font-weight:600;}}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{background:#133B38;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{background:#17504A; border-color:#2B6F67; box-shadow:inset 3px 0 0 #D9A441;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) :is(p,span) {{color:#FFF !important;}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:focus-visible) {{outline:2px solid #D9A441;}}
[data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(odd) {{margin-top:30px;}}
[data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(odd)::before {{position:absolute; top:-23px; left:4px; color:#6F9691; font-size:.76rem; font-weight:700;}}
[data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(3)::before {{content:"Understand";}}
[data-testid="stSidebar"] [role="radiogroup"] label:nth-of-type(5)::before {{content:"Act";}}
.side-card {{margin-top:28px; background:#102F2D; border:1px solid #1F4643; border-radius:12px; padding:14px 16px; font-size:.8rem; line-height:1.7; color:#8FB3AE;}}
.side-card b {{display:block; color:#FFF; font-size:.86rem;}}
.stDownloadButton button, [data-testid="stFileUploaderDropzone"] button {{background:{TEAL}; border:0; font-weight:700;}}
.stDownloadButton button *, [data-testid="stFileUploaderDropzone"] button {{color:#FFF !important;}}
.hero {{background:#0E3A37; border-radius:18px; padding:28px 32px; margin-bottom:18px; border-bottom:4px solid #D9A441;}}
.hero .t {{color:#FFF; font-size:1.9rem; font-weight:800; line-height:1.25; letter-spacing:-.025em;}}
.hero .s {{color:#D5E6E2; margin-top:8px; max-width:820px; line-height:1.6;}}
.grid {{display:grid; grid-template-columns:repeat(auto-fit,minmax(245px,1fr)); gap:14px; margin-bottom:18px;}}
.card {{background:#FFF; border:1px solid #E0E5EB; border-radius:14px; padding:18px 20px; box-shadow:0 6px 18px rgba(14,58,55,.06);}}
.card .l {{color:{MUTED}; font-weight:700; font-size:.82rem;}}
.card .v {{color:{INK}; font-size:1.8rem; font-weight:800; margin:3px 0;}}
.card .n {{color:{MUTED}; font-size:.86rem; line-height:1.55;}}
.tag {{display:inline-block; border-radius:20px; padding:3px 11px; font-size:.76rem; font-weight:800; color:#FFF;}}
.meter {{height:8px; background:#E8ECF0; border-radius:8px; margin:12px 0 5px;}}
.meter i {{display:block; height:8px; border-radius:8px; min-width:5px;}}
</style>""", unsafe_allow_html=True)


# ---------- Data and helpers ----------
@st.cache_data
def load(*names):
    for name in names:
        if (DATA / name).exists():
            return pd.read_csv(DATA / name)
    st.error(f"Missing file in {DATA.name}/: {names[0]}")
    st.stop()


@st.cache_resource
def load_model():
    try:
        model = xgb.XGBClassifier()
        model.load_model(str(MODELS / "xgboost_model.json"))
        features = json.loads((MODELS / "model_features.json").read_text())
        fill = np.asarray(json.loads((MODELS / "imputer_statistics.json").read_text()), float)
        return model, features, fill
    except Exception:
        return None, [], None


def html(x):
    st.markdown(x, unsafe_allow_html=True)


def grid(cards):
    html("<div class='grid'>" + "".join(f"<div class='card'>{c}</div>" for c in cards) + "</div>")


def card(label, value, note, extra=""):
    return f"<div class='l'>{escape(label)}</div><div class='v'>{escape(value)}</div><div class='n'>{escape(note)}</div>{extra}"


def tag(text, color):
    return f"<span class='tag' style='background:{color}'>{escape(text)}</span>"


def hero(title, sub):
    html(f"<div class='hero'><div class='t'>{escape(title)}</div><div class='s'>{escape(sub)}</div></div>")


def spark(values):
    v = np.asarray(values, float)
    y = 34 - (v - v.min()) / (np.ptp(v) or 1) * 30
    pts = " ".join(f"{x:.0f},{yy:.1f}" for x, yy in zip(np.linspace(0, 200, len(v)), y))
    return f"<svg viewBox='0 0 200 38' width='100%' height='38'><polyline points='{pts}' fill='none' stroke='{TEAL}' stroke-width='2.5'/></svg>"


def short(x):
    for size, unit in ((1e12, " T"), (1e9, " B"), (1e6, " M"), (1e3, " K")):
        if abs(x) >= size:
            return f"{x / size:,.1f}{unit}"
    return f"{x:,.0f}"


def plot(fig, title, note="", height=370):
    html(f"<h4 style='margin:6px 0 0'>{escape(title)}</h4><div style='color:{MUTED};font-size:.86rem;margin-bottom:6px'>{escape(note)}</div>")
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="#FFF", plot_bgcolor="#FFF",
                      font=dict(family="Manrope", color=INK), margin=dict(l=15, r=15, t=30, b=15),
                      legend=dict(orientation="h", y=1.1, title_text=""))
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})


SEGMENTS = load("customer_segmentation_pseudonymous.csv")
PLAYS = {
    "Rescue": (RUST, "Likely high-value but quiet by year-end", "Personal outreach this week. Ask what changed before offering anything.", "Share who transact again within 30 days"),
    "Protect": (TEAL, "Active core with a high chance", "Priority service and early-warning alerts. Avoid unnecessary discounts.", "Retention and value per customer"),
    "Grow": (GOLD, "Some potential", "Relevant second-product or repeat-use offer, tested against a control group.", "Extra value versus the control group"),
    "Nurture": ("#6B7885", "Low current chance", "Automated, low-cost messages only.", "Cost per reactivated customer"),
}


def scored_customers():
    new = st.session_state.get("uploaded_scores")
    scores = new if new is not None else load("customer_prediction_scores.csv")
    keys = [c for c in ["customer_ref"] if c in scores.columns]
    d = scores.drop(columns=["rfm_segment", "monetary", "recency"], errors="ignore")
    if keys:
        d = d.merge(SEGMENTS[["customer_ref", "rfm_segment", "recency", "monetary"]], on="customer_ref", how="left")
    else:
        d = d.assign(customer_ref=[f"Row {i + 1}" for i in range(len(d))], rfm_segment=None, recency=np.nan, monetary=np.nan)
    p, seg = d["predicted_probability"], d["rfm_segment"]
    d["play"] = np.select([seg.isin(["At Risk", "Hibernating"]) & (p >= 0.5),
                           seg.isin(["Champions", "Loyal Customers"]) & (p >= 0.5), p >= 0.2],
                          ["Rescue", "Protect", "Grow"], "Nurture")
    d["chance"] = p * 100
    return d.sort_values("chance", ascending=False), new is not None


values = SEGMENTS["monetary"].sort_values(ascending=False).to_numpy(float)
share_top = lambda k: values[:k].sum() / values.sum()

LOGO = ("<svg width='42' height='42' viewBox='0 0 42 42'><rect width='42' height='42' rx='12' fill='#D9A441'/>"
        "<path d='M10 13l11 18 11-18' fill='none' stroke='#0C2E2C' stroke-width='4.5' stroke-linecap='round' stroke-linejoin='round'/></svg>")
st.sidebar.markdown(f"<div class='brand'>{LOGO}<div><b>Vantage IQ</b><small>Customer Intelligence</small></div></div>",
                    unsafe_allow_html=True)
NAV = {"Command center": "space_dashboard", "Revenue pulse": "monitoring", "Customer portfolio": "groups",
       "Business drivers": "lightbulb", "Action center": "task_alt", "Campaign planner": "campaign"}
page = st.sidebar.radio("Menu", list(NAV), format_func=lambda x: f":material/{NAV[x]}: {x}",
                        label_visibility="collapsed")
st.sidebar.markdown(f"<div class='side-card'><b>Data coverage</b>January to December 2023<br>{len(SEGMENTS):,} customers</div>",
                    unsafe_allow_html=True)

# ---------- Command center ----------
if page == "Command center":
    m = load("monthly_kpi.csv")
    d, _ = scored_customers()
    hero(f"10 customers hold {share_top(10):.0%} of all transaction value",
         "Growth depends on a very small group. Protect it, rescue valuable customers who are slipping, and widen the base.")
    tiles = []
    for label, col in [("Transaction value", "transaction_value"), ("Transactions", "transaction_volume"),
                       ("Active customers", "active_customers"), ("Average transaction", "average_transaction_value")]:
        change = m[col].iloc[-1] / m[col].iloc[-2] - 1
        tiles.append(card(f"{label}, latest month", short(m[col].iloc[-1]),
                          f"{'▲' if change >= 0 else '▼'} {abs(change):.1%} against the previous month", spark(m[col])))
    grid(tiles)
    st.subheader("Decisions to make now")
    single = load("behavior_product_engagement.csv").query("active_products == 1")["customer_percentage"].sum()
    grid([
        tag("Urgent", RUST) + card("Manage concentration risk", f"{share_top(1):.0%} from one customer",
             "Verify the account, name an owner, and report results with and without it."),
        tag("This week", GOLD) + card("Rescue slipping customers", f"{(d['play'] == 'Rescue').sum():,} customers",
             "They scored high on 1 November but were quiet by year-end. Open the Action center for the list."),
        tag("This quarter", TEAL) + card("Test cross-selling", f"{single:.0f}% hold one product",
             "Run a controlled test. The data does not show that more products alone raise activity."),
    ])
    left, right = st.columns(2)
    with left:
        k = np.unique(np.geomspace(1, len(values), 80).astype(int))
        curve = pd.DataFrame({"Top customers": k, "Share of value (%)": np.cumsum(values)[k - 1] / values.sum() * 100})
        plot(px.area(curve, x="Top customers", y="Share of value (%)", log_x=True, color_discrete_sequence=[TEAL]),
             "Value concentration", f"Top 100: {share_top(100):.0%}. Top 1,000: {share_top(1000):.0%}.")
    with right:
        s = SEGMENTS.groupby("rfm_segment").agg(Customers=("monetary", "size"), Value=("monetary", "sum"))
        s = (s / s.sum() * 100).sort_values("Value")
        fig = go.Figure([go.Bar(y=s.index, x=s[c], name=f"Share of {c.lower()}", orientation="h", marker_color=col)
                         for c, col in [("Customers", GREY), ("Value", TEAL)]])
        plot(fig, "Headcount is not value", "Share of customers compared with share of value, in percent.")
    with st.expander("Before you decide: data notes"):
        st.write("Amounts are in the dataset's currency unit, not company revenue. One year of data cannot confirm seasonality. "
                 "23 exact duplicate transaction rows were flagged and kept. Observed links are not proof of cause.")

# ---------- Revenue pulse ----------
elif page == "Revenue pulse":
    m = load("monthly_kpi.csv")
    m["Month"] = pd.to_datetime(m["month"]).dt.strftime("%b")
    n, avg = m["transaction_volume"], m["transaction_value"] / m["transaction_volume"]
    m["More or fewer transactions"] = n.diff() * avg.shift()
    m["Bigger or smaller transactions"] = n * avg.diff()
    parts = m[["More or fewer transactions", "Bigger or smaller transactions"]].abs().sum()
    size_share = parts.iloc[1] / parts.sum()
    hero(f"{size_share:.0%} of monthly value swings come from transaction size" if size_share > 0.5
         else "Monthly value swings are driven mainly by transaction count",
         "Watch large transactions, not only traffic. A stable count can hide a large change in value.")
    idx = pd.DataFrame({"Month": m["Month"], "Value": m["transaction_value"] / m["transaction_value"].iloc[0] * 100,
                        "Count": n / n.iloc[0] * 100})
    plot(px.line(idx, x="Month", y=["Value", "Count"], markers=True, color_discrete_sequence=[TEAL, GOLD],
                 labels={"value": "Index, January = 100"}), "Value and count move differently", "Both start at 100 in January.")
    fig = px.bar(m.iloc[1:], x="Month", y=["More or fewer transactions", "Bigger or smaller transactions"],
                 color_discrete_sequence=[GOLD, TEAL], labels={"value": "Change in value"})
    fig.update_layout(barmode="relative")
    plot(fig, "What caused each monthly change", "Bars above zero added value. Bars below zero removed it.")
    types = load("transaction_type_performance (1).csv", "transaction_type_performance_1.csv")
    days = load("day_performance (1).csv", "day_performance_1.csv")
    left, right = st.columns(2)
    with left:
        plot(px.treemap(types, path=["type"], values="transaction_value", color="average_transaction_value",
                        color_continuous_scale=["#CFE3DF", TEAL]), "Where money flows", "Box size is total value; darker means larger transactions.", 340)
    with right:
        best = days["transaction_value"].max()
        fig = px.bar(days, x="day_name", y="transaction_value", labels={"day_name": "", "transaction_value": "Value"})
        fig.update_traces(marker_color=[GOLD if v == best else GREY for v in days["transaction_value"]])
        plot(fig, "Value by day", "The highest day is highlighted for capacity and monitoring plans.", 340)

# ---------- Customer portfolio ----------
elif page == "Customer portfolio":
    s = SEGMENTS.groupby("rfm_segment").agg(customers=("monetary", "size"), recency=("recency", "median"),
                                            frequency=("frequency", "median"), spend=("monetary", "median"),
                                            value=("monetary", "sum")).reset_index()
    hero("Each customer group needs a different move", "Position shows how recently and how often a group transacts. Bubble size shows its value.")
    fig = px.scatter(s, x="recency", y="frequency", size="value", color="rfm_segment", size_max=70, text="rfm_segment",
                     labels={"recency": "Typical days since last activity (left is better)", "frequency": "Typical transactions"})
    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)
    plot(fig, "Portfolio map", "Top left is healthy. Bottom right is drifting away.", 450)
    pick = st.selectbox("Explore a group", s.sort_values("value", ascending=False)["rfm_segment"])
    r = s.set_index("rfm_segment").loc[pick]
    grid([card("Customers", f"{r['customers']:,.0f}", f"{r['customers'] / len(SEGMENTS):.0%} of the base"),
          card("Share of value", f"{r['value'] / s['value'].sum():.1%}", "Of all transaction value"),
          card("Typical spend", short(r["spend"]), "Median per customer in 2023"),
          card("Last activity", f"{r['recency']:.0f} days", "Median, counted at year-end")])
    group = SEGMENTS[SEGMENTS["rfm_segment"] == pick].sort_values("monetary", ascending=False)
    cols = ["customer_ref", "recency", "frequency", "monetary", "business_segment"]
    st.dataframe(group[cols], use_container_width=True, hide_index=True, height=280)
    st.download_button("Download this group", group[cols].to_csv(index=False), "segment.csv", "text/csv")

# ---------- Business drivers ----------
elif page == "Business drivers":
    hero("Several popular assumptions do not hold in this data",
         "Before funding an initiative, check whether the lever it pulls is actually connected to the result.")
    # Effect sizes from notebook 07 (Spearman rho; rank-biserial for satisfaction).
    beliefs = [
        ("“More products mean more transactions”", "Not supported", RUST, 0.004, "Sell a second product for a specific need, and measure the extra activity."),
        ("“More app logins mean more money”", "Not supported", RUST, 0.002, "Stop using logins as a success target. Track completed transactions."),
        ("“Using more features means more money”", "Not supported", RUST, 0.001, "Improve the features tied to transacting before adding new ones."),
        ("“Happier customers are more active”", "Too small to act on", GOLD, 0.026, "Both activity groups have a median score of 4. The gap is detectable but negligible."),
        ("“More support tickets mean unhappier customers”", "Not supported", RUST, 0.002, "Review resolution quality and complaint topics, not ticket counts alone."),
    ]
    grid([tag(v, c) + f"<div class='v' style='font-size:1.12rem;margin-top:10px'>{escape(q)}</div>"
          f"<div class='meter'><i style='width:{e * 100}%;background:{c}'></i></div>"
          f"<div class='l'>Strength of link: {e:.3f} out of 1</div><div class='n' style='margin-top:8px'>{escape(a)}</div>"
          for q, v, c, e, a in beliefs])
    links = pd.DataFrame({"Link": ["Satisfaction and recommendation score", "Transaction count and total value",
                                   "Days inactive and transaction count", "Products and transaction count", "App logins and value"],
                          "Strength": [0.84, 0.58, 0.53, 0.004, 0.002]}).sort_values("Strength")
    fig = px.bar(links, x="Strength", y="Link", orientation="h", text_auto=".2f", range_x=[0, 1], labels={"Link": ""})
    fig.update_traces(marker_color=[GREY if v < 0.1 else TEAL for v in links["Strength"]])
    plot(fig, "What does move together", "Size of the link regardless of direction. Days inactive moves opposite to transaction count.", 330)
    grid([card("Use this", "Inactivity is a signal", "Customers inactive for longer tend to have fewer transactions. Trigger follow-ups on inactivity."),
          card("Do not confuse", "Happy is not active", "Satisfaction tracks willingness to recommend, yet barely relates to transaction activity."),
          card("Next step", "Run controlled tests", "These results describe links. Only a test with a control group shows what causes change.")])

# ---------- Action center ----------
elif page == "Action center":
    hero("Know who to contact, why, and what to do next",
         "Chance means the chance of ranking in the top 20% by transaction value in the following 30 days.")
    with st.expander("Rank a new customer file"):
        model, features, fill = load_model()
        if model is None:
            st.write("New-file ranking is unavailable. The historical list still works.")
        else:
            st.download_button("Download blank template", pd.DataFrame(columns=["customer_ref", *features]).to_csv(index=False), "template.csv", "text/csv")
            up = st.file_uploader("Upload completed CSV", type="csv")
            if up is not None:
                try:
                    raw = pd.read_csv(up)
                    x = raw[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(float)
                    st.session_state["uploaded_scores"] = raw.assign(predicted_probability=model.predict_proba(np.where(np.isnan(x), fill, x))[:, 1])
                    st.success(f"Ranked {len(raw):,} customers. {int(np.isnan(x).sum()):,} blank entries were filled with standard values.")
                except Exception:
                    st.error("Could not read this file. Use the template and keep all columns.")
    d, uploaded = scored_customers()
    grid([tag(k, v[0]) + card(v[1], f"{(d['play'] == k).sum():,}", v[2]) for k, v in PLAYS.items()])
    st.caption("Uploaded file." if uploaded else "Historical demonstration: chance as of 1 November 2023, customer group as of year-end.")
    left, right = st.columns([2, 1])
    with left:
        play = st.radio("Action list", list(PLAYS), horizontal=True)
        chosen = d.loc[d["play"] == play, ["customer_ref", "chance", "rfm_segment", "recency", "monetary"]]
        st.dataframe(chosen, use_container_width=True, hide_index=True, height=360, column_config={
            "customer_ref": "Customer", "rfm_segment": "Group", "recency": "Days inactive", "monetary": "2023 value",
            "chance": st.column_config.ProgressColumn("Chance", format="%.0f%%", min_value=0, max_value=100)})
        st.download_button(f"Download {len(chosen):,} customers", chosen.assign(action=PLAYS[play][2]).to_csv(index=False), f"{play.lower()}.csv", "text/csv")
    with right:
        st.markdown("#### Customer lookup")
        who = st.selectbox("Search customer", d["customer_ref"])
        r = d[d["customer_ref"] == who].iloc[0]
        color, _, action, kpi = PLAYS[r["play"]]
        group = r["rfm_segment"] if pd.notna(r["rfm_segment"]) else "Not available"
        grid([tag(r["play"], color) + card("Chance of high value", f"{r['chance']:.0f}%", f"Group: {group}. {action} Measure: {kpi.lower()}.")])

# ---------- Campaign planner ----------
else:
    d, uploaded = scored_customers()
    hero("Size the campaign before spending the budget", "A planning estimate based on your assumptions, not a promised return.")
    a, b, c = st.columns(3)
    audience = a.selectbox("Audience", ["All customers", *PLAYS])
    cost = b.number_input("Cost per contact", min_value=0.0, value=2.0, step=0.5)
    value = c.number_input("Value per high-value customer", min_value=0.0, value=20.0, step=5.0)
    pool = d if audience == "All customers" else d[d["play"] == audience]
    if pool.empty:
        st.info("No customers in this audience. Choose another one.")
        st.stop()
    p = np.sort(pool["predicted_probability"].to_numpy(float))[::-1]
    pct = st.slider("Share of the audience to contact (%)", 1, 100, 30)
    n = int(np.ceil(len(p) * pct / 100))
    profit = np.cumsum(p * value - cost)
    best = int(np.argmax(profit)) + 1 if profit.max() > 0 else 0
    grid([card("Contacts and budget", f"{n:,}", f"Cost: {n * cost:,.0f}"),
          card("Expected high-value", f"{p[:n].sum():,.0f}", f"Random picks from this audience: about {n * p.mean():,.0f}"),
          card("Estimated net value", f"{profit[n - 1]:,.0f}", "Expected value minus contact cost"),
          card("Most profitable size", f"{best:,}", f"Estimate at that size: {profit[best - 1]:,.0f}" if best else "No size pays off")])
    curve = pd.DataFrame({"Customers contacted": np.arange(1, len(p) + 1), "Estimated net value": profit})
    fig = px.area(curve, x="Customers contacted", y="Estimated net value", color_discrete_sequence=[TEAL])
    fig.add_vline(x=n, line_dash="dot", line_color=RUST, annotation_text="Your plan")
    plot(fig, "Where extra contacts stop paying off", "Test against a control group to measure what the campaign really changes.")