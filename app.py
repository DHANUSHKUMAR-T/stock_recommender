import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Rs 500+ Stock Recommender", layout="wide")
st.title("Rs 500+ Stock Recommender (ML Pipeline)")
st.caption("Load your .pkl bundle, filter stock picks, and test custom inputs locally in VS Code.")

# --- Sidebar: Load .pkl and set filter inputs ---
st.sidebar.header("Model & Filter Inputs")
pkl_path = st.sidebar.text_input("PKL File Path", value="nasdaq_rs500_recommender.pkl")

if not os.path.exists(pkl_path):
    st.error(f"Could not find `{pkl_path}`. Put the `.pkl` file in your VS Code project folder or update the path.")
    st.stop()

@st.cache_resource
def load_bundle(path: str):
    return joblib.load(path)

bundle = load_bundle(pkl_path)
model = bundle["model"]
feature_cols = bundle["feature_cols"]
recs_df = bundle.get("recommendations_rs500_plus", pd.DataFrame()).copy()

if recs_df.empty:
    st.warning("No pre-scored recommendations were found inside the `.pkl` file.")
    st.stop()

# Ensure Price_INR exists even if USD_TO_INR is adjusted in the UI
base_usd_to_inr = float(bundle.get("usd_to_inr", 91.96))
usd_to_inr = st.sidebar.number_input(
    "USD to INR Rate",
    min_value=1.0,
    max_value=500.0,
    value=base_usd_to_inr,
    step=0.5,
)

if "Adj_Close_USD" in recs_df.columns:
    recs_df["Price_INR"] = (recs_df["Adj_Close_USD"] * usd_to_inr).round(2)

max_price_val = float(recs_df["Price_INR"].max())
default_min_price = min(500.0, max_price_val)

min_price_inr = st.sidebar.slider(
    "Minimum Price (INR)",
    min_value=0.0,
    max_value=max(1000.0, round(max_price_val, 2)),
    value=float(bundle.get("min_price_inr", default_min_price)),
    step=50.0,
)

min_pred_return = st.sidebar.slider(
    "Minimum Predicted Return (decimal)",
    min_value=-0.50,
    max_value=0.50,
    value=0.0,
    step=0.01,
)

top_k = st.sidebar.slider("Top Stocks to Display", min_value=1, max_value=100, value=15, step=1)

# --- Main Section 1: Filtered & Ranked Recommendations ---
st.subheader("Ranked Stock Recommendations")

filtered = recs_df[
    (recs_df["Price_INR"] >= min_price_inr)
    & (recs_df["Predicted_20d_Return"] >= min_pred_return)
].sort_values("Predicted_20d_Return", ascending=False).head(top_k).reset_index(drop=True)

filtered["Rank"] = filtered.index + 1

col1, col2, col3 = st.columns(3)
col1.metric("Matching Stocks Shown", len(filtered))
col2.metric(
    "Top Predicted Return",
    f"{filtered['Predicted_20d_Return'].iloc[0]:.2%}" if not filtered.empty else "N/A",
)
col3.metric("Price Floor", f"₹{min_price_inr:,.2f}")

display_cols = [
    c for c in ["Rank", "Symbol", "Security Name", "Date", "Adj_Close_USD", "Price_INR", "Predicted_20d_Return"]
    if c in filtered.columns
]
st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

st.divider()

# --- Main Section 2: Interactive Custom Input Tester ---
st.subheader("Test Custom Feature Inputs")
st.write("Select a stock to prefill its features, adjust any input, and run a live prediction from the loaded model.")

selected_symbol = st.selectbox("Prefill from Stock", options=recs_df["Symbol"].tolist())
base_row = recs_df[recs_df["Symbol"] == selected_symbol].iloc[0]

input_values = {}
grid_cols = st.columns(2)
for idx, col in enumerate(feature_cols):
    default_val = float(base_row[col]) if col in base_row and pd.notna(base_row[col]) else 0.0
    target_col = grid_cols[idx % 2]
    input_values[col] = target_col.number_input(
        label=col,
        value=default_val,
        format="%.6f",
        key=f"input_{col}",
    )

if st.button("Predict Return for Custom Input", type="primary"):
    X_custom = pd.DataFrame([input_values])[feature_cols]
    pred_val = float(model.predict(X_custom)[0])
    st.success(f"Predicted Return for **{selected_symbol}** (with custom inputs): **{pred_val:.2%}** ({pred_val:.4f})")