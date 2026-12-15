Rs 500+ Stock Recommender (ML Pipeline & Streamlit UI)
A two-part machine learning workflow that trains a LightGBM return-scoring model on historical Nasdaq stock data (jacksoncrow/stock-market-dataset), converts prices from USD to INR to filter for stocks priced at ₹500 or above, exports a .pkl bundle, and provides an interactive Streamlit dashboard for filtering picks and testing custom feature inputs locally in VS Code.

Disclaimer: This project is for learning, experimentation, and portfolio prototyping—not financial or investment advice. The base jacksoncrow/stock-market-dataset snapshot ends on April 1, 2020, and currency conversion (USD_TO_INR) is configurable for simulation purposes.

Project Structure
Plaintext
stock_recommender_app/
├── app.py                        # Streamlit web UI for filtering & custom feature testing
├── nasdaq_rs500_recommender.pkl  # Saved model bundle + pre-scored Rs 500+ recommendations
├── README.md                     # Project documentation
└── .venv/                        # Local Python virtual environment (ignored in git)
1. Model Training & .pkl Generation (Google Colab)
Run the training pipeline in Google Colab using kagglehub.dataset_download("jacksoncrow/stock-market-dataset").

The pipeline loads symbols_valid_meta.csv (filtering out ETFs where ETF == "Y"), processes daily stock CSVs using Adj Close and Volume, converts prices to INR (price_inr = Adj Close * USD_TO_INR), and engineers time-series features:

price_inr — Adjusted close converted to INR

ret_1d, ret_5d, ret_20d — 1-, 5-, and 20-day percentage returns

vol_20d — 20-day rolling volatility of daily returns

ma_ratio_10_50 — Relative spread between 10-day and 50-day moving averages

hl_spread_pct — Intraday (High - Low) / Low range ratio

vol_ratio_20d — Current volume relative to 20-day average volume

Uses a chronological (time-based) split to train a LGBMRegressor predicting target_ret_20d (20-trading-day forward return), filters stocks meeting the INR price and volume thresholds, ranks them, and saves everything into nasdaq_rs500_recommender.pkl.

2. Running the Streamlit UI Locally (VS Code)
Prerequisites
Python 3.10+ installed on Windows/macOS/Linux (python added to PATH / App execution alias disabled on Windows).

nasdaq_rs500_recommender.pkl and app.py placed in your project folder.

Setup & Launch (PowerShell / VS Code Terminal)
PowerShell
# 1. Create and activate virtual environment
python -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

# 2. Install required packages
python -m pip install --upgrade pip
python -m pip install streamlit pandas numpy lightgbm scikit-learn joblib

# 3. Start the Streamlit app
streamlit run app.py
3. Features in the Streamlit App
Sidebar Controls:

Load a custom .pkl file path.

Adjust the USD to INR Rate and recalculate INR prices dynamically.

Filter by Minimum Price (INR) (default ₹500.00), Minimum Predicted Return, and Top Stocks to Display.

Ranked Stock Recommendations Table: Displays top matching stocks sorted by predicted 20-day forward return alongside summary metrics.

Custom Feature Input Tester: Prefill feature values from any stock (such as BSL), tweak individual inputs, and click Predict Return for Custom Input for live model inference.

4. Troubleshooting Common Issues
python opens Microsoft Store: Disable Windows App execution aliases for python.exe / python3.exe or use py -m venv .venv.

Activate.ps1 blocked by execution policy: Run Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned (or -Scope Process for a single session).

streamlit not recognized: Confirm (.venv) is active and run python -m pip install streamlit.

AttributeError: 'super' object has no attribute 'get_params' when unpickling: Align scikit-learn and lightgbm versions between Colab and .venv, or save/predict using model.booster_ in the .pkl bundle.
