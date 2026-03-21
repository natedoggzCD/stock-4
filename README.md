# stock-4

End-to-end ensemble ML pipeline for short-term stock price prediction in Jupyter notebooks. Research prototype targeting 70% accuracy on held-out data.

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange) ![License](https://img.shields.io/badge/License-MIT-green)

## Overview

Predicts 1-day and 1-week stock price movements by combining classical ML models (tree-based, SVM) with LSTM deep learning via stacked ensemble architecture. Uses time-series cross-validation to prevent data leakage.

## Features

- **Multi-Timeframe Data** — 30 days hourly + 2 years daily OHLCV data
- **Feature Engineering** — Technical indicators, volume stats, lagged returns, aggregated hourly statistics
- **Ensemble Architecture** — Random Forest, SVM, LightGBM, CatBoost, XGBoost, LSTM combined via meta-learner
- **Proper Validation** — Time-series cross-validation with no data leakage
- **Comprehensive Metrics** — Accuracy, precision, recall, F1, ROC-AUC, calibration
- **Visual Output** — ROC curves, confusion matrices, calibration plots, feature importance tables

## Quick Start

```bash
# Clone the repo
git clone https://github.com/natedoggzCD/stock-4.git
cd stock-4

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```

Open `stock_short_term_ensemble.ipynb` to run the full pipeline, or `get_test_data.ipynb` to download fresh data.

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `stock_short_term_ensemble.ipynb` | Full ensemble training & evaluation pipeline |
| `get_test_data.ipynb` | Download daily/hourly stock data for testing |

## Data Files

| File | Description |
|------|-------------|
| `daily_2y_1d_long.csv` | 2 years of daily OHLCV data |
| `hourly_30d_1h_long.csv` | 30 days of hourly OHLCV data |

## Dependencies

- **pandas / numpy** — Data manipulation
- **scikit-learn** — Classical ML models
- **lightgbm / catboost / xgboost** — Gradient boosting
- **tensorflow** — LSTM neural networks
- **yfinance** — Data download
- **matplotlib / seaborn** — Visualization

## License

[MIT](LICENSE)
