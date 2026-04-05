import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

st.set_page_config(page_title="NorthPeak Foods – Sales Analytics", layout="wide", page_icon="📊")

FILE = "NorthPeak_Foods_Masked_Data_Pack.xlsx"

# ── Load data ──────────────────────────────────────────────────────────────────
@st.cache_data
def load():
    def read(sheet):
        df = pd.read_excel(FILE, sheet_name=sheet, header=None)
        # Find row where any cell looks like a column header (no spaces, has underscores or is 'Channel')
        for i, row in df.iterrows():
            vals = [str(v) for v in row.tolist()]
            if any("_" in v or v in ("Channel","Customer","Family") for v in vals if v != "nan" and isinstance(v, str)):
                df.columns = df.iloc[i]
                return df.iloc[i + 1:].reset_index(drop=True).dropna(how="all")
        df.columns = df.iloc[0]
        return df.iloc[1:].reset_index(drop=True).dropna(how="all")

    monthly   = read("Monthly_Revenue_EBITDA")
    channel   = read("Exhibit_Channel_YTD")
    accounts  = read("Exhibit_Top_Accounts_YTD")
    family    = read("Exhibit_Family_YTD")
    budget    = read("Exhibit_Budget_Risk")
    board     = read("FYC_Board_Control")

    def read_detail(sheet):
        df = pd.read_excel(FILE, sheet_name=sheet, header=None)
        hr = df[df.iloc[:, 0].astype(str).str.contains("Fiscal_Year_Code", na=False)].index[0]
        df.columns = df.iloc[hr]
        return df.iloc[hr + 1:].reset_index(drop=True).dropna(subset=["Fiscal_Year_Code"])

    fya = read_detail("FYA_Actual_Detail")
    fyb = read_detail("FYB_Actual_Detail")
    fyc = read_detail("FYC_Actual_YTD_Detail")
    detail = pd.concat([fya, fyb, fyc], ignore_index=True)

    num_cols = ["Revenue_kMU","Adj_EBITDA_kMU","Adj_EBITDA_Margin_Pct",
                "Actual_YTD_kMU","Budget_YTD_kMU","Prior_YTD_kMU",
                "Actual_vs_Budget_%","Actual_vs_Prior_%","Actual_Share_%",
                "Cumulative_Share_%","Remaining_Budget_kMU","New_Cust_Family_kMU",
                "New_Cust_SKU_kMU","New_Cust_Family_Share_%","New_Cust_SKU_Share_%",
                "NEW_Flag_Share_%","Fiscal_Period","Budget_Revenue_kMU","Budget_GP_kMU",
                "Budget_GM_Pct","Budget_OpEx_kMU","Budget_Adj_EBITDA_kMU",
                "Budget_EBITDA_Margin_Pct","Actual_Revenue_kMU","Actual_GP_kMU",
                "Actual_GM_Pct","Actual_OpEx_kMU","Actual_Adj_EBITDA_kMU",
                "Actual_EBITDA_Margin_Pct"]
    for df in [monthly, channel, accounts, family, budget, board]:
        for c in df.columns:
            if c in num_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["Sales_MU","Margin_Excl_Freight_MU","Margin_Excl_Freight_Pct",
              "Total_Cost_MU","Margin_After_Freight_MU","Margin_After_Freight_Pct",
              "Freight_MU","Labor_COGS_MU","Material_COGS_MU","Overhead_COGS_MU",
              "Promo_Discount_MU","Invoice_Discount_MU","LI_Discount_MU",
              "Fiscal_Period","Quantity_VU","Weight_VU"]:
        if c in detail.columns:
            detail[c] = pd.to_numeric(detail[c], errors="coerce")

    monthly["Year_Code"] = monthly["Year_Code"].astype(str).str.strip()
    monthly["Fiscal_Period"] = pd.to_numeric(monthly["Fiscal_Period"], errors="coerce")
    return monthly, channel, accounts, family, budget, board, detail

monthly, channel, accounts, family, budget, board, detail = load()

# ── Colour palette ─────────────────────────────────────────────────────────────
BLUE   = "#2563EB"
GREEN  = "#16A34A"
RED    = "#DC2626"
AMBER  = "#D97706"
GREY   = "#6B7280"
BG     = "#F8FAFC"

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📊 NorthPeak Foods")
    st.markdown("Sales & Margin Analytics")
    st.divider()
    page = st.radio("Navigation", [
        "🏠 Executive Summary",
        "📅 Revenue & EBITDA Trend",
        "📡 Channel Performance",
        "👥 Top Accounts",
        "🛍️ Product Family Mix",
        "⚠️ Budget Risk",
        "🔍 Detail Explorer",
        "🤖 XGBoost Forecast",
    ])
    st.divider()
    st.caption("Data: NorthPeak Foods Masked Pack\nCurrency: kMU (000s)")

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def kpi(col, label, value, delta=None, delta_label="vs budget"):
    with col:
        if delta is not None:
            color = GREEN if delta >= 0 else RED
            delta_str = f"{'▲' if delta>=0 else '▼'} {abs(delta):.1%} {delta_label}"
        else:
            delta_str = ""
            color = BLUE
        st.markdown(f"""
        <div style='background:#fff;border-radius:12px;padding:18px 22px;border:1px solid #E5E7EB;'>
            <div style='font-size:13px;color:{GREY};margin-bottom:4px;'>{label}</div>
            <div style='font-size:26px;font-weight:700;color:#111827;'>{value}</div>
            <div style='font-size:12px;color:{color};margin-top:4px;'>{delta_str}</div>
        </div>""", unsafe_allow_html=True)

def section(title):
    st.markdown(f"### {title}")
    st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – EXECUTIVE SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Executive Summary":
    st.title("Executive Summary")
    st.caption("High-level snapshot across all fiscal years")

    # KPIs from channel YTD
    ch = channel.dropna(subset=["Actual_YTD_kMU"])
    total_actual = ch["Actual_YTD_kMU"].sum()
    total_budget = ch["Budget_YTD_kMU"].sum()
    total_prior  = ch["Prior_YTD_kMU"].sum()

    c1,c2,c3,c4 = st.columns(4)
    kpi(c1, "YTD Revenue (kMU)",   f"{total_actual:,.0f}", (total_actual-total_budget)/total_budget)
    kpi(c2, "YTD Budget (kMU)",    f"{total_budget:,.0f}")
    kpi(c3, "vs Prior Year",       f"{(total_actual-total_prior)/total_prior:+.1%}", (total_actual-total_prior)/total_prior, "vs PY")

    # EBITDA from board
    bd_actual = board.dropna(subset=["Actual_Adj_EBITDA_kMU"])
    ytd_ebitda = bd_actual["Actual_Adj_EBITDA_kMU"].sum()
    ytd_rev    = bd_actual["Actual_Revenue_kMU"].sum()
    kpi(c4, "YTD Adj. EBITDA Margin", f"{ytd_ebitda/ytd_rev:.1%}")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # Revenue by year bar
    with col1:
        section("Annual Revenue by Year (kMU)")
        yr = monthly.groupby("Year_Code")["Revenue_kMU"].sum().reset_index()
        fig = px.bar(yr, x="Year_Code", y="Revenue_kMU",
                     color="Year_Code", color_discrete_sequence=[BLUE, GREEN, AMBER],
                     labels={"Revenue_kMU":"Revenue (kMU)","Year_Code":"Fiscal Year"},
                     text_auto=".3s")
        fig.update_layout(showlegend=False, plot_bgcolor=BG, paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    # EBITDA margin by year
    with col2:
        section("Avg. Adj. EBITDA Margin by Year")
        margin = monthly.groupby("Year_Code").apply(
            lambda x: (x["Adj_EBITDA_kMU"].sum() / x["Revenue_kMU"].sum()) * 100
        ).reset_index(name="EBITDA_Margin_Pct")
        fig2 = px.bar(margin, x="Year_Code", y="EBITDA_Margin_Pct",
                      color="Year_Code", color_discrete_sequence=[BLUE, GREEN, AMBER],
                      labels={"EBITDA_Margin_Pct":"EBITDA Margin (%)","Year_Code":"Fiscal Year"},
                      text_auto=".1f")
        fig2.update_layout(showlegend=False, plot_bgcolor=BG, paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    # Channel share pie
    col3, col4 = st.columns(2)
    with col3:
        section("Revenue Share by Channel (YTD)")
        ch_clean = channel.dropna(subset=["Channel","Actual_YTD_kMU"])
        ch_clean = ch_clean[ch_clean["Actual_YTD_kMU"] > 0]
        fig3 = px.pie(ch_clean, names="Channel", values="Actual_YTD_kMU",
                      color_discrete_sequence=px.colors.qualitative.Set2, hole=0.4)
        fig3.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        section("Customer Concentration (Top 5, YTD)")
        top5 = accounts.dropna(subset=["Customer_Code","Actual_YTD_kMU"]).head(5)
        fig4 = px.bar(top5, x="Actual_YTD_kMU", y="Customer_Code", orientation="h",
                      color="Actual_YTD_kMU", color_continuous_scale="Blues",
                      labels={"Actual_YTD_kMU":"Revenue (kMU)","Customer_Code":"Customer"})
        fig4.update_layout(showlegend=False, coloraxis_showscale=False,
                           plot_bgcolor=BG, paper_bgcolor="white", yaxis={"autorange":"reversed"})
        st.plotly_chart(fig4, use_container_width=True)

    # Key insight callouts
    st.markdown("### 💡 Key Insights")
    top_cust = accounts.dropna(subset=["Actual_YTD_kMU"]).iloc[0]
    top_fam   = family.dropna(subset=["Actual_YTD_kMU"]).iloc[0]
    branded_row = channel[channel["Channel"]=="Branded"].squeeze()
    pl_row      = channel[channel["Channel"]=="Private Label"].squeeze()

    ins = [
        f"**Customer concentration risk:** {top_cust['Customer_Code']} alone accounts for **{top_cust['Actual_Share_%']:.1%}** of YTD revenue — a single-customer dependency worth watching.",
        f"**Private Label dominance:** Private Label makes up **{pl_row['Actual_Share_%']:.1%}** of channel mix and is the only channel beating budget (+{pl_row['Actual_vs_Budget_%']:.1%}).",
        f"**Branded underperformance:** Branded revenue is **{abs(branded_row['Actual_vs_Budget_%']):.1%}** below budget and **{abs(branded_row['Actual_vs_Prior_%']):.1%}** below prior year — needs attention.",
        f"**Top product family:** {top_fam['Family_Code']} is the strongest performer at **{top_fam['Actual_vs_Budget_%']:.1%}** above budget and **{top_fam['Actual_vs_Prior_%']:.1%}** above prior year.",
        f"**Food Service gap:** Food Service channel shows **zero** YTD revenue vs {channel[channel['Channel']=='Food Service']['Prior_YTD_kMU'].values[0]:,.0f} kMU prior year — likely a lost channel or customer exit.",
    ]
    for i in ins:
        st.markdown(f"- {i}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – REVENUE & EBITDA TREND
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📅 Revenue & EBITDA Trend":
    st.title("Revenue & EBITDA Trend")

    years = sorted(monthly["Year_Code"].dropna().unique().tolist())
    sel_years = st.multiselect("Select fiscal years", years, default=years)
    df_m = monthly[monthly["Year_Code"].isin(sel_years)].copy()
    df_m = df_m.sort_values(["Year_Code","Fiscal_Period"])
    df_m["Label"] = df_m["Year_Code"] + " " + df_m["Month_Name"].astype(str)

    section("Monthly Revenue (kMU)")
    fig = px.line(df_m, x="Label", y="Revenue_kMU", color="Year_Code",
                  markers=True, color_discrete_sequence=[BLUE, GREEN, AMBER],
                  labels={"Revenue_kMU":"Revenue (kMU)", "Label":"Month"})
    fig.update_layout(plot_bgcolor=BG, paper_bgcolor="white", xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Monthly Adj. EBITDA (kMU)")
        fig2 = px.bar(df_m, x="Label", y="Adj_EBITDA_kMU", color="Year_Code",
                      barmode="group", color_discrete_sequence=[BLUE, GREEN, AMBER],
                      labels={"Adj_EBITDA_kMU":"EBITDA (kMU)", "Label":"Month"})
        fig2.update_layout(plot_bgcolor=BG, paper_bgcolor="white", xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        section("EBITDA Margin % by Month")
        df_m["Margin_Pct"] = df_m["Adj_EBITDA_Margin_Pct"] * 100
        fig3 = px.line(df_m, x="Label", y="Margin_Pct", color="Year_Code",
                       markers=True, color_discrete_sequence=[BLUE, GREEN, AMBER],
                       labels={"Margin_Pct":"EBITDA Margin (%)", "Label":"Month"})
        fig3.add_hline(y=20, line_dash="dot", line_color=GREY, annotation_text="20% target")
        fig3.update_layout(plot_bgcolor=BG, paper_bgcolor="white", xaxis_tickangle=-45)
        st.plotly_chart(fig3, use_container_width=True)

    section("FYC Board Control: Budget vs Actual (Revenue kMU)")
    bd = board.dropna(subset=["Month_Name"]).copy()
    bd["Fiscal_Period"] = pd.to_numeric(bd["Fiscal_Period"], errors="coerce")
    bd = bd.sort_values("Fiscal_Period")
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(x=bd["Month_Name"], y=bd["Budget_Revenue_kMU"], name="Budget", marker_color=GREY))
    fig4.add_trace(go.Bar(x=bd["Month_Name"], y=bd["Actual_Revenue_kMU"], name="Actual", marker_color=BLUE))
    fig4.update_layout(barmode="group", plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="Revenue (kMU)")
    st.plotly_chart(fig4, use_container_width=True)

    section("FYC Gross Margin % — Budget vs Actual")
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(x=bd["Month_Name"], y=bd["Budget_GM_Pct"]*100,
                              name="Budget GM%", line=dict(color=GREY, dash="dash")))
    fig5.add_trace(go.Scatter(x=bd["Month_Name"], y=bd["Actual_GM_Pct"]*100,
                              name="Actual GM%", line=dict(color=GREEN)))
    fig5.update_layout(plot_bgcolor=BG, paper_bgcolor="white", yaxis_title="Gross Margin (%)")
    st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – CHANNEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📡 Channel Performance":
    st.title("Channel Performance")

    ch = channel.dropna(subset=["Channel"]).copy()
    ch = ch[ch["Channel"].notna() & (ch["Channel"] != "nan")]
    ch_data = ch[ch["Actual_YTD_kMU"].notna()]

    c1,c2,c3 = st.columns(3)
    for i,(col, label, field, bfield) in enumerate([
        (c1,"Best vs Budget","Actual_vs_Budget_%","Budget_YTD_kMU"),
        (c2,"Best vs Prior Year","Actual_vs_Prior_%","Prior_YTD_kMU"),
        (c3,"Largest by Revenue","Actual_YTD_kMU","Budget_YTD_kMU"),
    ]):
        best = ch_data.dropna(subset=[field]).sort_values(field, ascending=(field=="Actual_YTD_kMU")).iloc[-1]
        with col:
            st.metric(label, best["Channel"],
                      f"{best[field]:+.1%}" if "Pct" in field or "%" in field else f"{best[field]:,.0f} kMU")

    st.markdown("<br>", unsafe_allow_html=True)
    section("Channel: Actual vs Budget vs Prior Year (kMU)")

    fig = go.Figure()
    for series, color, name in [
        ("Prior_YTD_kMU",  GREY,  "Prior Year"),
        ("Budget_YTD_kMU", AMBER, "Budget"),
        ("Actual_YTD_kMU", BLUE,  "Actual"),
    ]:
        fig.add_trace(go.Bar(x=ch_data["Channel"], y=ch_data[series], name=name, marker_color=color))
    fig.update_layout(barmode="group", plot_bgcolor=BG, paper_bgcolor="white", yaxis_title="kMU")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Actual vs Budget % by Channel")
        ch_sorted = ch_data.sort_values("Actual_vs_Budget_%")
        colors = [RED if v < 0 else GREEN for v in ch_sorted["Actual_vs_Budget_%"]]
        fig2 = go.Figure(go.Bar(x=ch_sorted["Channel"],
                                 y=ch_sorted["Actual_vs_Budget_%"]*100,
                                 marker_color=colors, text=[f"{v:.1%}" for v in ch_sorted["Actual_vs_Budget_%"]],
                                 textposition="outside"))
        fig2.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                           yaxis_title="Variance (%)", yaxis_ticksuffix="%")
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        section("Revenue Share % by Channel (Actual YTD)")
        fig3 = px.pie(ch_data[ch_data["Actual_YTD_kMU"]>0],
                      names="Channel", values="Actual_YTD_kMU", hole=0.45,
                      color_discrete_sequence=px.colors.qualitative.Pastel)
        fig3.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig3, use_container_width=True)

    section("Remaining Budget Risk by Channel (kMU)")
    bud = budget.dropna(subset=["Channel"]).copy()
    bud = bud[bud["Remaining_Budget_kMU"].notna()]
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(x=bud["Channel"], y=bud["Remaining_Budget_kMU"], name="Total Remaining", marker_color=GREY))
    fig4.add_trace(go.Bar(x=bud["Channel"], y=bud["New_Cust_Family_kMU"], name="New Cust/Family Combos", marker_color=AMBER))
    fig4.add_trace(go.Bar(x=bud["Channel"], y=bud["New_Cust_SKU_kMU"], name="New Cust/SKU Combos", marker_color=RED))
    fig4.update_layout(barmode="group", plot_bgcolor=BG, paper_bgcolor="white", yaxis_title="kMU")
    st.plotly_chart(fig4, use_container_width=True)

    st.info("⚠️ **Budget risk summary:** ~9% of remaining budget is tied to new customer-family combos, ~12.1% to new customer-SKU combos, and ~10.7% is explicitly flagged NEW in the plan. These represent execution risk.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – TOP ACCOUNTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Top Accounts":
    st.title("Top Accounts Analysis")

    acc = accounts.dropna(subset=["Customer_Code","Actual_YTD_kMU"]).copy()
    acc = acc[acc["Actual_YTD_kMU"] > 0].reset_index(drop=True)

    section("Revenue Waterfall — Top 15 Customers (YTD)")
    fig = go.Figure(go.Waterfall(
        name="Revenue", orientation="v",
        x=acc["Customer_Code"].tolist(),
        y=acc["Actual_YTD_kMU"].tolist(),
        connector={"line": {"color": GREY}},
        increasing={"marker": {"color": BLUE}},
    ))
    fig.update_layout(showlegend=False, plot_bgcolor=BG, paper_bgcolor="white",
                      yaxis_title="Revenue (kMU)", xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Cumulative Revenue Share (Pareto)")
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=acc["Customer_Code"], y=acc["Actual_YTD_kMU"],
                               name="Revenue (kMU)", marker_color=BLUE))
        fig2.add_trace(go.Scatter(x=acc["Customer_Code"],
                                   y=acc["Cumulative_Share_%"]*100,
                                   name="Cumulative %", yaxis="y2",
                                   line=dict(color=RED, width=2), mode="lines+markers"))
        fig2.update_layout(
            yaxis=dict(title="Revenue (kMU)"),
            yaxis2=dict(title="Cumulative Share (%)", overlaying="y", side="right",
                        range=[0, 105], ticksuffix="%"),
            plot_bgcolor=BG, paper_bgcolor="white", xaxis_tickangle=-30,
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        section("Actual vs Budget % by Customer")
        acc_s = acc.sort_values("Actual_vs_Budget_%")
        colors = [RED if v < 0 else GREEN for v in acc_s["Actual_vs_Budget_%"]]
        fig3 = go.Figure(go.Bar(x=acc_s["Customer_Code"],
                                 y=acc_s["Actual_vs_Budget_%"]*100,
                                 marker_color=colors,
                                 text=[f"{v:.0%}" for v in acc_s["Actual_vs_Budget_%"]],
                                 textposition="outside"))
        fig3.add_hline(y=0, line_color=GREY, line_dash="dash")
        fig3.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                           yaxis_title="vs Budget (%)", xaxis_tickangle=-30)
        st.plotly_chart(fig3, use_container_width=True)

    section("Actual vs Prior Year % by Customer")
    acc_py = acc.sort_values("Actual_vs_Prior_%")
    colors2 = [RED if v < 0 else GREEN for v in acc_py["Actual_vs_Prior_%"]]
    fig4 = go.Figure(go.Bar(x=acc_py["Customer_Code"],
                             y=acc_py["Actual_vs_Prior_%"]*100,
                             marker_color=colors2,
                             text=[f"{v:.0%}" for v in acc_py["Actual_vs_Prior_%"]],
                             textposition="outside"))
    fig4.add_hline(y=0, line_color=GREY, line_dash="dash")
    fig4.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="vs Prior Year (%)", xaxis_tickangle=-30)
    st.plotly_chart(fig4, use_container_width=True)

    section("Top Accounts Data Table")
    disp = acc.copy()
    for c in ["Actual_vs_Budget_%","Actual_vs_Prior_%","Actual_Share_%","Cumulative_Share_%"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(lambda v: f"{v:.1%}" if pd.notna(v) else "")
    for c in ["Actual_YTD_kMU","Budget_YTD_kMU","Prior_YTD_kMU"]:
        if c in disp.columns:
            disp[c] = disp[c].apply(lambda v: f"{v:,.0f}" if pd.notna(v) else "")
    st.dataframe(disp, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – PRODUCT FAMILY MIX
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🛍️ Product Family Mix":
    st.title("Product Family Mix")

    fam = family.dropna(subset=["Family_Code","Actual_YTD_kMU"]).copy()
    fam = fam[fam["Actual_YTD_kMU"] > 0].sort_values("Actual_YTD_kMU", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        section("Revenue by Product Family (YTD)")
        fig = px.bar(fam, x="Actual_YTD_kMU", y="Family_Code", orientation="h",
                     color="Actual_YTD_kMU", color_continuous_scale="Blues",
                     labels={"Actual_YTD_kMU":"Revenue (kMU)","Family_Code":"Family"})
        fig.update_layout(coloraxis_showscale=False, plot_bgcolor=BG, paper_bgcolor="white",
                          yaxis={"autorange":"reversed"})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("Family Revenue Share (YTD)")
        fig2 = px.treemap(fam, path=["Family_Code"], values="Actual_YTD_kMU",
                          color="Actual_YTD_kMU", color_continuous_scale="Blues")
        fig2.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    section("Actual vs Budget & Prior Year % by Family")
    fam_m = fam.copy()
    fig3 = go.Figure()
    colors_bud = [RED if v < 0 else GREEN for v in fam_m["Actual_vs_Budget_%"]]
    colors_py  = [RED if v < 0 else BLUE  for v in fam_m["Actual_vs_Prior_%"]]
    fig3.add_trace(go.Bar(x=fam_m["Family_Code"], y=fam_m["Actual_vs_Budget_%"]*100,
                           name="vs Budget", marker_color=colors_bud))
    fig3.add_trace(go.Bar(x=fam_m["Family_Code"], y=fam_m["Actual_vs_Prior_%"]*100,
                           name="vs Prior Year", marker_color=colors_py, opacity=0.7))
    fig3.add_hline(y=0, line_color=GREY, line_dash="dash")
    fig3.update_layout(barmode="group", plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="Variance (%)", xaxis_tickangle=-30)
    st.plotly_chart(fig3, use_container_width=True)

    # Margin by family from detail
    section("Avg. Margin After Freight % by Family (FYC YTD)")
    det_fyc = detail[detail["Fiscal_Year_Code"]=="FYC"].copy()
    if "Margin_After_Freight_Pct" in det_fyc.columns and "Family_Code" in det_fyc.columns:
        fam_margin = det_fyc.groupby("Family_Code").apply(
            lambda x: (x["Margin_After_Freight_MU"].sum() / x["Sales_MU"].sum()) if x["Sales_MU"].sum() > 0 else 0
        ).reset_index(name="Margin_Pct")
        fam_margin = fam_margin[fam_margin["Margin_Pct"]>0].sort_values("Margin_Pct", ascending=False).head(15)
        colors_m = [GREEN if v >= 0.20 else AMBER if v >= 0.10 else RED for v in fam_margin["Margin_Pct"]]
        fig4 = go.Figure(go.Bar(x=fam_margin["Family_Code"], y=fam_margin["Margin_Pct"]*100,
                                 marker_color=colors_m, text=[f"{v:.1%}" for v in fam_margin["Margin_Pct"]],
                                 textposition="outside"))
        fig4.add_hline(y=20, line_color=GREY, line_dash="dot", annotation_text="20%")
        fig4.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                           yaxis_title="Margin After Freight (%)", xaxis_tickangle=-30)
        st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 – BUDGET RISK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚠️ Budget Risk":
    st.title("Remaining Budget Risk")
    st.caption("How attainable is the rest of FYC budget based on historical patterns?")

    bud = budget.dropna(subset=["Channel","Remaining_Budget_kMU"]).copy()

    c1,c2,c3 = st.columns(3)
    total_rem = bud["Remaining_Budget_kMU"].sum()
    new_fam   = bud["New_Cust_Family_kMU"].sum()
    new_sku   = bud["New_Cust_SKU_kMU"].sum()
    kpi(c1, "Total Remaining Budget (kMU)", f"{total_rem:,.0f}")
    kpi(c2, "New Cust/Family Risk (kMU)",   f"{new_fam:,.0f}", new_fam/total_rem, "of budget")
    kpi(c3, "New Cust/SKU Risk (kMU)",      f"{new_sku:,.0f}", new_sku/total_rem, "of budget")

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        section("Remaining Budget by Channel")
        fig = px.bar(bud, x="Channel", y="Remaining_Budget_kMU",
                     color="Channel", color_discrete_sequence=px.colors.qualitative.Set2,
                     labels={"Remaining_Budget_kMU":"Remaining Budget (kMU)"},
                     text_auto=".3s")
        fig.update_layout(showlegend=False, plot_bgcolor=BG, paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("New Business Risk Share by Channel")
        bud["New_Fam_Share"] = bud["New_Cust_Family_Share_%"] * 100
        bud["New_SKU_Share"]  = bud["New_Cust_SKU_Share_%"] * 100
        bud["NEW_Share"]      = bud["NEW_Flag_Share_%"] * 100
        fig2 = go.Figure()
        for field, name, color in [
            ("New_Fam_Share",  "New Cust/Family %", AMBER),
            ("New_SKU_Share",  "New Cust/SKU %",    RED),
            ("NEW_Share",      "NEW Flag %",         "#7C3AED"),
        ]:
            fig2.add_trace(go.Bar(x=bud["Channel"], y=bud[field], name=name, marker_color=color))
        fig2.update_layout(barmode="group", plot_bgcolor=BG, paper_bgcolor="white",
                           yaxis_title="Share (%)", yaxis_ticksuffix="%")
        st.plotly_chart(fig2, use_container_width=True)

    section("Stacked Budget Decomposition — Total vs At-Risk Portions")
    bud["Safe_Budget"] = bud["Remaining_Budget_kMU"] - bud["New_Cust_SKU_kMU"]
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(x=bud["Channel"], y=bud["Safe_Budget"], name="Established Combos", marker_color=GREEN))
    fig3.add_trace(go.Bar(x=bud["Channel"], y=bud["New_Cust_Family_kMU"], name="New Cust/Family", marker_color=AMBER))
    fig3.add_trace(go.Bar(x=bud["Channel"], y=bud["New_Cust_SKU_kMU"], name="New Cust/SKU", marker_color=RED))
    fig3.update_layout(barmode="stack", plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="Budget (kMU)")
    st.plotly_chart(fig3, use_container_width=True)

    st.warning("""
    **Risk Summary**
    - **9.0%** of remaining budget is tied to customer-family combinations with no FYA/FYB history
    - **12.1%** is tied to customer-SKU combinations absent from history  
    - **10.7%** is explicitly flagged as NEW in the plan
    
    **Recommended action:** Prioritize account management focus on Private Label (largest remaining budget) and validate new business pipeline for Club channel, which has the highest new SKU risk share at 26.6%.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 – DETAIL EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Detail Explorer":
    st.title("Transaction Detail Explorer")
    st.caption("Drill into shipment-level data across FYA, FYB, and FYC YTD")

    col1, col2, col3 = st.columns(3)
    with col1:
        yr_filter = st.multiselect("Fiscal Year", sorted(detail["Fiscal_Year_Code"].dropna().unique()),
                                   default=sorted(detail["Fiscal_Year_Code"].dropna().unique()))
    with col2:
        ch_opts = detail["Channel"].dropna().unique().tolist() if "Channel" in detail.columns else []
        ch_filter = st.multiselect("Channel", sorted(ch_opts), default=sorted(ch_opts))
    with col3:
        fam_opts = detail["Family_Code"].dropna().unique().tolist() if "Family_Code" in detail.columns else []
        fam_filter = st.multiselect("Product Family", sorted(fam_opts), default=sorted(fam_opts))

    mask = (
        detail["Fiscal_Year_Code"].isin(yr_filter) &
        detail["Channel"].isin(ch_filter) &
        detail["Family_Code"].isin(fam_filter)
    )
    filtered = detail[mask].copy()
    st.markdown(f"**{len(filtered):,} rows** matching filters")

    col1, col2 = st.columns(2)
    with col1:
        section("Revenue by Channel (filtered)")
        rev_ch = filtered.groupby("Channel")["Sales_MU"].sum().reset_index()
        fig = px.pie(rev_ch, names="Channel", values="Sales_MU", hole=0.4,
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        section("Revenue by Product Family (filtered, top 10)")
        rev_fam = filtered.groupby("Family_Code")["Sales_MU"].sum().nlargest(10).reset_index()
        fig2 = px.bar(rev_fam, x="Family_Code", y="Sales_MU",
                      color="Sales_MU", color_continuous_scale="Blues",
                      labels={"Sales_MU":"Revenue (MU)","Family_Code":"Family"})
        fig2.update_layout(coloraxis_showscale=False, plot_bgcolor=BG, paper_bgcolor="white")
        st.plotly_chart(fig2, use_container_width=True)

    section("Margin After Freight % by Channel (filtered)")
    if "Margin_After_Freight_MU" in filtered.columns:
        marg = filtered.groupby("Channel").apply(
            lambda x: x["Margin_After_Freight_MU"].sum() / x["Sales_MU"].sum() * 100 if x["Sales_MU"].sum() > 0 else 0
        ).reset_index(name="Margin_Pct")
        colors_m = [GREEN if v >= 20 else AMBER if v >= 10 else RED for v in marg["Margin_Pct"]]
        fig3 = go.Figure(go.Bar(x=marg["Channel"], y=marg["Margin_Pct"],
                                 marker_color=colors_m, text=[f"{v:.1f}%" for v in marg["Margin_Pct"]],
                                 textposition="outside"))
        fig3.add_hline(y=20, line_dash="dot", line_color=GREY)
        fig3.update_layout(plot_bgcolor=BG, paper_bgcolor="white", yaxis_title="Margin (%)")
        st.plotly_chart(fig3, use_container_width=True)

    section("Monthly Revenue Trend (filtered)")
    if "Fiscal_Period" in filtered.columns:
        trend = filtered.groupby(["Fiscal_Year_Code","Fiscal_Period"])["Sales_MU"].sum().reset_index()
        trend["Label"] = trend["Fiscal_Year_Code"] + " P" + trend["Fiscal_Period"].astype(int).astype(str)
        fig4 = px.line(trend, x="Label", y="Sales_MU", color="Fiscal_Year_Code",
                       markers=True, color_discrete_sequence=[BLUE, GREEN, AMBER],
                       labels={"Sales_MU":"Revenue (MU)","Label":"Period"})
        fig4.update_layout(plot_bgcolor=BG, paper_bgcolor="white", xaxis_tickangle=-45)
        st.plotly_chart(fig4, use_container_width=True)

    with st.expander("📋 Raw data sample (first 500 rows)"):
        st.dataframe(filtered.head(500), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 8 – XGBOOST FORECAST
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 XGBoost Forecast":
    st.title("XGBoost Revenue Forecast")
    st.caption("Train an XGBoost model on historical monthly revenue and forecast the remaining FYC months")

    # ── Prepare monthly data ──────────────────────────────────────────────────
    df_raw = monthly.copy()
    df_raw["Fiscal_Period"] = pd.to_numeric(df_raw["Fiscal_Period"], errors="coerce")
    df_raw["Revenue_kMU"]   = pd.to_numeric(df_raw["Revenue_kMU"],   errors="coerce")
    df_raw["Adj_EBITDA_kMU"] = pd.to_numeric(df_raw["Adj_EBITDA_kMU"], errors="coerce")
    df_raw["Year_Code"]     = df_raw["Year_Code"].astype(str).str.strip()
    df_raw = df_raw.dropna(subset=["Fiscal_Period","Revenue_kMU"])

    year_map = {"FYA": 1, "FYB": 2, "FYC": 3}
    df_raw["Year_Num"] = df_raw["Year_Code"].map(year_map)
    df_raw = df_raw.sort_values(["Year_Num","Fiscal_Period"]).reset_index(drop=True)
    df_raw["t"] = range(len(df_raw))  # global time index

    # ── Feature engineering ───────────────────────────────────────────────────
    df_feat = df_raw.copy()
    df_feat["lag_1"]      = df_feat["Revenue_kMU"].shift(1)
    df_feat["lag_2"]      = df_feat["Revenue_kMU"].shift(2)
    df_feat["lag_12"]     = df_feat["Revenue_kMU"].shift(12)   # same month prior year
    df_feat["roll_3"]     = df_feat["Revenue_kMU"].shift(1).rolling(3).mean()
    df_feat["roll_6"]     = df_feat["Revenue_kMU"].shift(1).rolling(6).mean()
    df_feat["month_sin"]  = np.sin(2 * np.pi * df_feat["Fiscal_Period"] / 12)
    df_feat["month_cos"]  = np.cos(2 * np.pi * df_feat["Fiscal_Period"] / 12)
    df_feat = df_feat.dropna()

    features = ["t","Year_Num","Fiscal_Period","lag_1","lag_2","lag_12",
                "roll_3","roll_6","month_sin","month_cos"]
    target   = "Revenue_kMU"

    # Train = FYA + FYB, Test = FYC actuals so far
    train = df_feat[df_feat["Year_Code"].isin(["FYA","FYB"])]
    test  = df_feat[df_feat["Year_Code"] == "FYC"]

    # ── Sidebar controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("#### 🤖 Model Settings")
        n_estimators  = st.slider("Trees (n_estimators)", 50, 500, 200, 50)
        max_depth      = st.slider("Max Depth", 2, 8, 4)
        learning_rate  = st.select_slider("Learning Rate", [0.01, 0.05, 0.1, 0.2, 0.3], value=0.1)
        forecast_months = st.slider("Months to Forecast Ahead", 1, 10, 10)

    # ── Train model ───────────────────────────────────────────────────────────
    @st.cache_data
    def train_model(ne, md, lr):
        model = XGBRegressor(n_estimators=ne, max_depth=md, learning_rate=lr,
                             random_state=42, verbosity=0)
        model.fit(train[features], train[target])
        return model

    model = train_model(n_estimators, max_depth, learning_rate)

    # ── In-sample metrics ─────────────────────────────────────────────────────
    train_preds = model.predict(train[features])
    train_rmse  = np.sqrt(mean_squared_error(train[target], train_preds))
    train_mae   = mean_absolute_error(train[target], train_preds)
    train_mape  = np.mean(np.abs((train[target].values - train_preds) / train[target].values)) * 100

    # ── Test metrics (FYC actuals) ────────────────────────────────────────────
    test_has_data = len(test) > 0
    if test_has_data:
        test_preds = model.predict(test[features])
        test_rmse  = np.sqrt(mean_squared_error(test[target], test_preds))
        test_mae   = mean_absolute_error(test[target], test_preds)
        test_mape  = np.mean(np.abs((test[target].values - test_preds) / test[target].values)) * 100

    # ── KPI cards ─────────────────────────────────────────────────────────────
    st.markdown("### Model Performance")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Train RMSE (kMU)", f"{train_rmse:,.0f}")
    with col2:
        st.metric("Train MAE (kMU)", f"{train_mae:,.0f}")
    with col3:
        st.metric("Train MAPE", f"{train_mape:.1f}%")
    with col4:
        if test_has_data:
            st.metric("FYC Test RMSE (kMU)", f"{test_rmse:,.0f}")
        else:
            st.metric("FYC Test RMSE", "N/A")

    st.info("""
    **How to read these:** RMSE and MAE are in kMU — lower is better.
    MAPE is the average % error per month — under 10% is considered good for sales forecasting.
    Train metrics show fit on FYA+FYB. Test RMSE shows how well it predicted the FYC months we already have.
    """)

    # ── Roll-forward forecast for remaining FYC months ────────────────────────
    fyc_actual_periods = df_raw[df_raw["Year_Code"]=="FYC"]["Fiscal_Period"].tolist()
    remaining_periods  = [p for p in range(1, 13) if p not in fyc_actual_periods][:forecast_months]

    history = df_raw.copy()
    future_rows = []

    for period in remaining_periods:
        last_t    = history["t"].max() + 1
        lag1      = history["Revenue_kMU"].iloc[-1]
        lag2      = history["Revenue_kMU"].iloc[-2] if len(history) > 1 else lag1
        lag12     = history[history["Fiscal_Period"] == period]["Revenue_kMU"].values
        lag12_val = lag12[-1] if len(lag12) > 0 else history["Revenue_kMU"].mean()
        roll3     = history["Revenue_kMU"].iloc[-3:].mean()
        roll6     = history["Revenue_kMU"].iloc[-6:].mean()
        msin      = np.sin(2 * np.pi * period / 12)
        mcos      = np.cos(2 * np.pi * period / 12)

        row_feat = pd.DataFrame([{
            "t": last_t, "Year_Num": 3, "Fiscal_Period": period,
            "lag_1": lag1, "lag_2": lag2, "lag_12": lag12_val,
            "roll_3": roll3, "roll_6": roll6,
            "month_sin": msin, "month_cos": mcos
        }])
        pred = model.predict(row_feat)[0]

        month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                       7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        new_row = pd.DataFrame([{
            "Year_Code":"FYC","Fiscal_Period":period,
            "Month_Name": month_names[period],
            "Revenue_kMU": pred, "Year_Num":3, "t": last_t
        }])
        history   = pd.concat([history, new_row], ignore_index=True)
        future_rows.append({"Fiscal_Period": period, "Month_Name": month_names[period],
                             "Forecast_kMU": pred})

    forecast_df = pd.DataFrame(future_rows)

    # ── Main forecast chart ───────────────────────────────────────────────────
    section("Actual vs Predicted vs Forecast")

    fig = go.Figure()

    # FYA actuals
    fya_d = df_raw[df_raw["Year_Code"]=="FYA"]
    fig.add_trace(go.Scatter(x=fya_d["Month_Name"], y=fya_d["Revenue_kMU"],
                              name="FYA Actual", line=dict(color=GREY, dash="dot"), mode="lines+markers"))

    # FYB actuals
    fyb_d = df_raw[df_raw["Year_Code"]=="FYB"]
    fig.add_trace(go.Scatter(x=fyb_d["Month_Name"], y=fyb_d["Revenue_kMU"],
                              name="FYB Actual", line=dict(color=GREEN, dash="dot"), mode="lines+markers"))

    # FYC actuals
    fyc_d = df_raw[df_raw["Year_Code"]=="FYC"].sort_values("Fiscal_Period")
    fig.add_trace(go.Scatter(x=fyc_d["Month_Name"], y=fyc_d["Revenue_kMU"],
                              name="FYC Actual", line=dict(color=BLUE, width=3), mode="lines+markers",
                              marker=dict(size=8)))

    # FYC model fit on actuals
    if test_has_data:
        test_plot = test.copy()
        test_plot["Predicted"] = test_preds
        fig.add_trace(go.Scatter(x=test_plot["Month_Name"], y=test_plot["Predicted"],
                                  name="FYC Model Fit", line=dict(color=AMBER, dash="dash"), mode="lines+markers"))

    # Forecast
    if len(forecast_df) > 0:
        fig.add_trace(go.Scatter(x=forecast_df["Month_Name"], y=forecast_df["Forecast_kMU"],
                                  name="FYC Forecast", line=dict(color=RED, dash="dash", width=3),
                                  mode="lines+markers", marker=dict(size=8, symbol="diamond")))

    fig.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                      yaxis_title="Revenue (kMU)", xaxis_title="Month",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    # ── Forecast table ────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        section("Remaining FYC Forecast (kMU)")
        if len(forecast_df) > 0:
            disp_fc = forecast_df.copy()
            disp_fc["Forecast_kMU"] = disp_fc["Forecast_kMU"].apply(lambda x: f"{x:,.0f}")
            st.dataframe(disp_fc[["Month_Name","Forecast_kMU"]].rename(
                columns={"Month_Name":"Month","Forecast_kMU":"Forecast (kMU)"}),
                use_container_width=True, hide_index=True)

            total_remaining = forecast_df["Forecast_kMU"].sum()
            fyc_actual_rev  = df_raw[df_raw["Year_Code"]=="FYC"]["Revenue_kMU"].sum()
            projected_total = fyc_actual_rev + total_remaining
            st.metric("Projected FYC Full-Year Revenue", f"{projected_total:,.0f} kMU",
                      delta=f"{total_remaining:,.0f} kMU still to come")
        else:
            st.info("All FYC months have actuals — nothing left to forecast.")

    with col2:
        section("Feature Importance")
        importance = pd.DataFrame({
            "Feature": features,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=True)

        feature_labels = {
            "lag_1": "Last Month Revenue", "lag_2": "2 Months Ago",
            "lag_12": "Same Month Last Year", "roll_3": "3-Month Rolling Avg",
            "roll_6": "6-Month Rolling Avg", "month_sin": "Month (sin)",
            "month_cos": "Month (cos)", "t": "Time Index",
            "Year_Num": "Fiscal Year", "Fiscal_Period": "Month Number"
        }
        importance["Feature"] = importance["Feature"].map(feature_labels)

        fig2 = go.Figure(go.Bar(
            x=importance["Importance"], y=importance["Feature"],
            orientation="h", marker_color=BLUE,
            text=[f"{v:.3f}" for v in importance["Importance"]],
            textposition="outside"
        ))
        fig2.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                           xaxis_title="Importance Score", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Train vs actual fit chart ─────────────────────────────────────────────
    section("Model Fit — Predicted vs Actual (Training Data FYA + FYB)")
    train_plot = train.copy()
    train_plot["Predicted"] = train_preds
    train_plot["Label"] = train_plot["Year_Code"] + " " + train_plot["Month_Name"].astype(str)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=train_plot["Label"], y=train_plot["Revenue_kMU"],
                               name="Actual", line=dict(color=BLUE, width=2), mode="lines+markers"))
    fig3.add_trace(go.Scatter(x=train_plot["Label"], y=train_plot["Predicted"],
                               name="Predicted", line=dict(color=RED, dash="dash", width=2), mode="lines+markers"))
    fig3.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="Revenue (kMU)", xaxis_tickangle=-45)
    st.plotly_chart(fig3, use_container_width=True)

    # ── Residuals ─────────────────────────────────────────────────────────────
    section("Residuals (Actual − Predicted)")
    train_plot["Residual"] = train_plot["Revenue_kMU"] - train_plot["Predicted"]
    res_colors = [GREEN if v >= 0 else RED for v in train_plot["Residual"]]
    fig4 = go.Figure(go.Bar(x=train_plot["Label"], y=train_plot["Residual"],
                             marker_color=res_colors,
                             text=[f"{v:,.0f}" for v in train_plot["Residual"]],
                             textposition="outside"))
    fig4.add_hline(y=0, line_color=GREY, line_dash="dash")
    fig4.update_layout(plot_bgcolor=BG, paper_bgcolor="white",
                       yaxis_title="Residual (kMU)", xaxis_tickangle=-45)
    st.plotly_chart(fig4, use_container_width=True)
    st.caption("Green bars = model under-predicted (actual was higher). Red bars = model over-predicted. Bars close to zero = good fit.")
