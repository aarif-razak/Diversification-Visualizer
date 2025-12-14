import streamlit as st
import numpy as np
import plotly.graph_objects as go
import yfinance as yf
import pandas as pd

st.title("Two-Asset Efficient Frontier & Sharpe Ratio Line")

# ======================
# Sidebar inputs
# ======================
st.sidebar.header("Inputs")

use_real_data = st.sidebar.checkbox("Use Historical Stock Data", value=True)

ticker1 = st.sidebar.text_input("Ticker 1", value="AAPL")
ticker2 = st.sidebar.text_input("Ticker 2", value="MSFT")
lookback_years = st.sidebar.slider("Lookback Period (Years)", 1, 10, 5)

rf = st.sidebar.slider("Risk-Free Rate", 0.0, 0.1, 0.02, 0.005)

# Manual inputs (used only if real data is OFF)
r1 = st.sidebar.slider("Expected Return: Stock 1", -0.2, 0.2, 0.10, 0.01)
r2 = st.sidebar.slider("Expected Return: Stock 2", -0.2, 0.2, 0.07, 0.01)
s1 = st.sidebar.slider("Volatility (Std Dev): Stock 1", 0.0, 0.5, 0.15, 0.01)
s2 = st.sidebar.slider("Volatility (Std Dev): Stock 2", 0.0, 0.5, 0.10, 0.01)
rho = st.sidebar.slider("Correlation", -1.0, 1.0, 0.2, 0.01)

# ======================
# Load historical data
# ======================
if use_real_data:
    try:
        end_date = pd.Timestamp.today()
        start_date = end_date - pd.DateOffset(years=lookback_years)

        prices = yf.download(
            [ticker1, ticker2],
            start=start_date,
            end=end_date,
            auto_adjust=False,
            progress=False
        )

        # Validate download
        if prices.empty:
            st.sidebar.error("No data returned from Yahoo Finance")
            st.stop()

        prices = prices["Adj Close"]

        # Ensure DataFrame even if one ticker
        if isinstance(prices, pd.Series):
            st.sidebar.error("One or more tickers failed to load")
            st.stop()

        # Drop rows with missing values
        prices = prices.dropna()

        if prices.shape[1] < 2:
            st.sidebar.error("Both tickers must have valid data")
            st.stop()

        returns = np.log(prices / prices.shift(1)).dropna()

        r1 = returns[ticker1].mean() * 252
        r2 = returns[ticker2].mean() * 252

        s1 = returns[ticker1].std() * np.sqrt(252)
        s2 = returns[ticker2].std() * np.sqrt(252)

        rho = returns[ticker1].corr(returns[ticker2])

        st.sidebar.success("Historical data loaded successfully")

    except Exception as e:
        st.sidebar.error(f"Error loading data: {e}")
        st.stop()

# ======================
# Portfolio calculations
# ======================
weights = np.linspace(0, 1, 200)

rp = weights * r1 + (1 - weights) * r2

varp = (
    weights**2 * s1**2
    + (1 - weights)**2 * s2**2
    + 2 * weights * (1 - weights) * rho * s1 * s2
)
sp = np.sqrt(varp)

# Guard against divide-by-zero
sharpe = np.where(sp > 0, (rp - rf) / sp, np.nan)

# Optimal Sharpe portfolio
i = np.nanargmax(sharpe)
opt_sigma = sp[i]
opt_return = rp[i]
opt_sharpe = sharpe[i]

# Sharpe (CAL) line
x_line = np.linspace(0, max(sp) * 1.1, 100)
y_line = rf + opt_sharpe * x_line

# ======================
# Plot
# ======================
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=sp, y=rp,
    mode="lines",
    name="Efficient Frontier",
    line=dict(color="blue")
))

fig.add_trace(go.Scatter(
    x=[opt_sigma], y=[opt_return],
    mode="markers+text",
    name="Optimal Portfolio",
    text=["Optimal"],
    textposition="top center",
    marker=dict(size=10, color="red")
))

fig.add_trace(go.Scatter(
    x=x_line, y=y_line,
    mode="lines",
    name=f"Sharpe Ratio Line (S={opt_sharpe:.2f})",
    line=dict(color="green", dash="dash")
))

fig.update_layout(
    title="Risk vs Expected Return with Sharpe Ratio Line",
    xaxis_title="Portfolio Risk (σ)",
    yaxis_title="Expected Return",
    legend=dict(x=0.01, y=0.99),
    width=800,
    height=600
)

st.plotly_chart(fig)

# ======================
# Output stats
# ======================
st.write(f"### Optimal Weight in Stock 1: **{weights[i]:.2f}**")
st.write(f"### Optimal Expected Return: **{opt_return:.3f}**")
st.write(f"### Optimal Portfolio Risk: **{opt_sigma:.3f}**")
st.write(f"### Maximum Sharpe Ratio: **{opt_sharpe:.3f}**")

# ======================
# Show estimated inputs
# ======================
if use_real_data:
    st.subheader("Estimated Annualized Parameters")
    st.write(f"{ticker1} Expected Return: {r1:.2%}")
    st.write(f"{ticker2} Expected Return: {r2:.2%}")
    st.write(f"{ticker1} Volatility: {s1:.2%}")
    st.write(f"{ticker2} Volatility: {s2:.2%}")
    st.write(f"Correlation: {rho:.2f}")
