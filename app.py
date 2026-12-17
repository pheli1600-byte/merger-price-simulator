"""Streamlit app: pick two firms, see the predicted price effects.

Run with:  streamlit run app.py
"""

import plotly.express as px
import streamlit as st

from mergersim import compare_all_pairs, estimate_logit, load_cereal, run_merger

st.set_page_config(page_title="Merger Price-Effects Simulator", layout="wide")


@st.cache_data
def setup():
    df = load_cereal()
    return df, estimate_logit(df)


@st.cache_data
def all_pairs(_df, _demand):
    return compare_all_pairs(_df, _demand)


df, demand = setup()
firms = sorted(df["firm_ids"].unique())

st.title("Merger Price-Effects Simulator")
st.caption(
    "Logit demand estimated by 2SLS on Nevo's (2000) ready-to-eat cereal teaching dataset "
    "(24 brands, 94 city-quarter markets). Firm names are anonymized in the data."
)

with st.sidebar:
    st.header("Merger")
    a = st.selectbox("Acquiring firm", firms, index=0, format_func=lambda f: f"Firm {f}")
    b = st.selectbox("Target firm", [f for f in firms if f != a], index=0, format_func=lambda f: f"Firm {f}")
    eff = st.slider("Marginal-cost savings for merged firm", 0, 20, 0, format="%d%%") / 100
    st.divider()
    st.metric("Estimated price sensitivity (alpha)", f"{demand.alpha:.1f}", help="2SLS with product fixed effects")
    st.caption(f"Standard error {demand.alpha_se:.2f}. OLS (biased) gives {demand.alpha_ols:.1f}.")

summary = run_merger(df, demand, (a, b), eff)
m, p = summary.markets, summary.products

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg. change in HHI", f"{m['delta_hhi'].mean():,.0f}")
c2.metric("Price change, merging brands", f"{m['avg_pct_price_change_merging'].mean():+.2f}%")
c3.metric("Price change, all brands", f"{m['avg_pct_price_change'].mean():+.2f}%")
c4.metric("Consumer surplus change", f"{m['cs_change_pct_of_spending'].mean():+.2f}%",
          help="As a percent of pre-merger cereal spending, averaged over markets")

st.subheader("Does a bigger HHI jump mean bigger price increases?")
fig = px.scatter(
    m, x="delta_hhi", y="avg_pct_price_change_merging", hover_name="market_ids",
    labels={"delta_hhi": "Change in HHI", "avg_pct_price_change_merging": "Price change of merging brands (%)"},
)
fig.add_vline(x=100, line_dash="dot", annotation_text="2023 Guidelines: +100")
st.plotly_chart(fig, width="stretch")

st.subheader("Brand-level effects (average across markets)")
brand = (
    p.groupby(["product_ids", "firm_ids", "merging"], as_index=False)
    .agg(price_change_pct=("pct_price_change", "mean"), margin=("margin", "mean"), guppi=("guppi", "mean"))
    .sort_values("price_change_pct", ascending=False)
)
brand["margin"] *= 100
brand["guppi"] *= 100
st.dataframe(
    brand.rename(columns={"product_ids": "Brand", "firm_ids": "Firm", "merging": "Merging?",
                          "price_change_pct": "Price change %", "margin": "Margin %", "guppi": "GUPPI %"}),
    hide_index=True, width="stretch",
)

st.subheader("Every possible two-firm merger, ranked by predicted price increase")
st.dataframe(all_pairs(df, demand).round(2), hide_index=True, width="stretch")

with st.expander("Assumptions and limitations"):
    st.markdown(
        """
- **Logit demand** assumes customers who leave a brand switch to others in proportion to their
  market shares. Real cereal buyers who leave a kids' cereal are more likely to pick another kids'
  cereal. A nested logit or random-coefficients (BLP) model would capture that.
- **Bertrand pricing** assumes firms compete on price and nothing else changes (no new entry,
  no repositioning, no advertising response).
- **Costs are inferred**, not observed. In one of 2,256 product-markets the model implies a
  slightly negative marginal cost, a known symptom of logit's restrictive substitution patterns.
- The dataset is a teaching dataset designed to resemble real scanner data, not a real filing.
"""
    )
