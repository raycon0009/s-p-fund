# S&P 500 (SPY) Analysis and Next-Day Price Prediction

Exploratory data analysis and machine-learning modelling of the SPDR S&P 500 ETF
(ticker **SPY**), using daily price data from 1993 to 2020.

## What's in here

| File | Description |
|------|-------------|
| `sp500_analysis.py` | Main Python script: loads the data, builds the exploratory charts, and trains the models. |
| `sp500_analysis.ipynb` | Google Colab notebook version of the same analysis (uploads `spy.csv` via a button). |
| `SP500_ML_Analysis_Report.docx` | Written report: dataset, models, full code, output screenshots, and an inference section. |
| `spy.csv` | The dataset (daily SPY prices, 1993–2020). |

## Dataset

A historical daily price series for the SPDR S&P 500 ETF, downloaded from **Kaggle**
(originally sourced from Yahoo Finance). 7,029 trading days from 29 Jan 1993 to 24 Dec 2020.
Columns: `Date, Open, High, Low, Close, Adj Close, Volume`.

## Models (scikit-learn)

- **Logistic Regression** — classifies whether the next day closes up or down.
- **Random Forest Classifier** — same up/down classification task.
- **Random Forest Regressor** — predicts the next day's closing price (scored with MSE / RMSE / R²).

Each model uses an 80/20 **time-ordered** split (train: 1993–2015, test: 2015–2020), so it is
never trained on future data, and is compared against a simple baseline.

## Key findings (honest limits)

- Both classifiers reach ~55.4% accuracy, barely above the 55.0% "always predict up" baseline —
  next-day market direction is close to unpredictable from past prices alone.
- The price regressor scores a **negative R²** (worse than the naive "tomorrow = today" forecast),
  because tree-based models cannot extrapolate above the price range seen in training.

These results are a realistic demonstration of why short-term market forecasting is hard, and of
why every model should be checked against a simple baseline.

## Run it

```bash
pip install numpy pandas matplotlib scipy scikit-learn
python sp500_analysis.py
```

The script reads `spy.csv` from the same folder and shows three figures.
