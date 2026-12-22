import altair as alt
import pandas as pd
import streamlit as st

import data as D
import model as M

st.set_page_config(page_title="stock-lens", layout="wide")
st.markdown(
    "<style>.block-container{padding-top:2rem;max-width:1180px}"
    "h1{letter-spacing:-.03em}"
    ".note{border-left:3px solid #e0a526;padding:.6rem 1rem;background:#1f2328;color:#c9c5bb;font-size:.9rem}"
    "</style>",
    unsafe_allow_html=True,
)

st.title("stock-lens")
st.caption("Can a model call tomorrow's direction for a stock? Test it honestly, day by day, against doing nothing.")

with st.sidebar:
    source = st.radio("Prices", ["Live ticker", "Upload CSV", "Synthetic random walk"])
    ticker, years, upload = "AAPL", 10, None
    if source == "Live ticker":
        ticker = st.text_input("Ticker", "AAPL").strip().upper()
        years = st.slider("Years of history", 4, 20, 10)
    elif source == "Upload CSV":
        upload = st.file_uploader("CSV with date and close columns", type="csv")
    model_name = st.selectbox("Model", list(M.MODELS))
    cost = st.slider("Cost per trade (basis points)", 0, 30, 5)
    st.caption("Refits every 21 trading days on past data only. The first 500 days are training only.")


@st.cache_data(show_spinner="Fetching prices…", ttl=3600)
def get_live(t, y):
    return D.load_live(t, y)


try:
    if source == "Live ticker":
        prices, label = get_live(ticker, years), ticker
    elif source == "Upload CSV":
        if upload is None:
            st.info("Upload a CSV, or switch to the synthetic data in the sidebar.")
            st.stop()
        prices, label = D.load_csv(upload), upload.name
    else:
        prices, label = D.synthetic(), "synthetic random walk"
except Exception as e:
    st.error(f"Couldn't load prices: {e}")
    st.stop()

try:
    with st.spinner("Walking forward…"):
        m, equity, next_up = M.run(prices, model_name, cost)
except Exception as e:
    st.error(str(e))
    st.stop()

if source == "Synthetic random walk":
    st.markdown('<div class="note">This is generated data with no signal in it. A model that scores well here is fooling itself, which makes it a handy sanity check.</div>', unsafe_allow_html=True)
st.markdown(f"**{label}**, tested on {m['days']:,} trading days from {m['start']:%b %Y}.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Direction accuracy", f"{m['accuracy']:.1%}", f"{(m['accuracy'] - m['always_up']) * 100:+.1f} pts vs always saying up")
c2.metric("Strategy return", f"{m['strategy_return']:+.0%}", f"{(m['strategy_return'] - m['hold_return']) * 100:+.0f} pts vs buy and hold")
c3.metric("Worst drawdown", f"{m['strategy_dd']:.0%}", f"hold: {m['hold_dd']:.0%}", delta_color="off")
c4.metric("Trades", f"{m['trades']}", f"in market {m['in_market']:.0%} of days", delta_color="off")

long = equity.reset_index(names="date").melt("date", var_name="series", value_name="growth of 1")
chart = (
    alt.Chart(long)
    .mark_line(strokeWidth=2)
    .encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("growth of 1:Q", scale=alt.Scale(zero=False), title="growth of 1 invested"),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=["Model strategy", "Buy and hold"], range=["#e0a526", "#7d8590"])),
        tooltip=["date:T", "series:N", alt.Tooltip("growth of 1:Q", format=".2f")],
    )
    .properties(height=340)
)
st.altair_chart(chart, width="stretch")

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Baselines to beat")
    base = pd.DataFrame({
        "approach": [model_name, "Always say up", "Same direction as yesterday"],
        "accuracy": [m["accuracy"], m["always_up"], m["same_as_yesterday"]],
    })
    bars = alt.Chart(base).mark_bar(height=22).encode(
        y=alt.Y("approach:N", sort=None, title=None),
        x=alt.X("accuracy:Q", scale=alt.Scale(domain=[0.4, 0.65]), axis=alt.Axis(format="%"), title=None),
        color=alt.condition(alt.datum.approach == model_name, alt.value("#e0a526"), alt.value("#4a5059")),
        tooltip=["approach", alt.Tooltip("accuracy:Q", format=".1%")],
    ).properties(height=130)
    st.altair_chart(bars, width="stretch")
with right:
    st.subheader("Latest read")
    st.metric("Model's chance of an up day next", f"{next_up:.0%}")
    st.caption("Treat this as a number from an experiment. It is not a recommendation.")

with st.expander("Why the results here are usually unexciting"):
    st.markdown(
        "- Daily returns are mostly noise, so honest accuracy tends to sit a point or two around 50 to 53%.\n"
        "- Every prediction uses only data available at that time. If you make it peek ahead, it will look brilliant and be worthless.\n"
        "- Costs matter. Try raising the cost slider and watch a trading strategy fall behind holding.\n"
        "- One ticker over one period proves little. Try several, and try the synthetic data too."
    )
