"""
Data download script for Experiment 3: S&P 500 empirical application.

Downloads daily closing prices for S&P 500 and nine candidate exogenous
covariates from Yahoo Finance via yfinance.

Data sources (documented for reproducibility):
- S&P 500: ^GSPC (Yahoo Finance)
- NASDAQ: ^IXIC (Yahoo Finance)
- Dow Jones: ^DJI (Yahoo Finance)
- Crude Oil: CL=F (Yahoo Finance, front-month futures)
- Natural Gas: NG=F (Yahoo Finance, front-month futures)
- Gold: GC=F (Yahoo Finance, front-month futures)
- Palladium: PA=F (Yahoo Finance, front-month futures)
- Rice: ZR=F (Yahoo Finance, rough rice futures)
- Steel: SLX (Yahoo Finance, VanEck Steel ETF as proxy)
- Wheat: ZW=F (Yahoo Finance, wheat futures)

Note: Continuous futures proxies are used for commodities. Roll methodology
is implicit in Yahoo Finance's front-month contract data.
"""

from __future__ import annotations

import os
import sys
import warnings
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

# Try yfinance first, fall back to pandas_datareader
try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False
    warnings.warn("yfinance not available; using pandas_datareader")

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Ticker definitions
# Steel proxy: "X" (United States Steel Corp) has data from 2000;
# SLX (VanEck Steel ETF) only from 2006. Using X for longer history.
TICKERS = {
    "SP500":      "^GSPC",
    "NASDAQ":     "^IXIC",
    "DowJones":   "^DJI",
    "CrudeOil":   "CL=F",
    "NatGas":     "NG=F",
    "Gold":       "GC=F",
    "Palladium":  "PA=F",
    "Rice":       "ZR=F",
    "Steel":      "NUE",  # Nucor Corp (steel proxy, data from 2000-01-03)
    "Wheat":      "ZW=F",
}

START_DATE = "2000-01-01"
END_DATE = "2025-05-31"


def download_yfinance(
    tickers: Dict[str, str],
    start: str = START_DATE,
    end: str = END_DATE,
) -> pd.DataFrame:
    """
    Download daily closing prices from Yahoo Finance.

    Parameters
    ----------
    tickers : Dict[str, str]
        Mapping from series name to Yahoo Finance ticker.
    start : str
        Start date (YYYY-MM-DD).
    end : str
        End date (YYYY-MM-DD).

    Returns
    -------
    pd.DataFrame
        DataFrame with dates as index and series names as columns.
    """
    if not HAS_YFINANCE:
        raise ImportError("yfinance is required for data download")

    dfs = {}
    for name, ticker in tickers.items():
        try:
            data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
            if len(data) == 0:
                warnings.warn(f"No data for {name} ({ticker})")
                continue
            close = data["Close"].squeeze()
            close.name = name
            dfs[name] = close
            print(f"  Downloaded {name} ({ticker}): {len(close)} observations")
        except Exception as e:
            warnings.warn(f"Failed to download {name} ({ticker}): {e}")

    if not dfs:
        raise RuntimeError("No data downloaded successfully")

    df = pd.DataFrame(dfs)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def preprocess_data(
    raw_df: pd.DataFrame,
    response_col: str = "SP500",
) -> pd.DataFrame:
    """
    Preprocess raw price data for GARCH-X estimation.

    Steps:
    1. Drop rows with any missing values (intersection of available dates)
    2. Compute log returns for the response: r_t = 100 * log(P_t / P_{t-1})
    3. Keep price levels for exogenous covariates (positive by construction)
    4. Lag exogenous covariates by one period (X_{t-1})

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw closing prices with date index.
    response_col : str
        Column name for the response series (S&P 500).

    Returns
    -------
    pd.DataFrame
        Processed DataFrame with columns:
        - 'returns': S&P 500 log returns (response)
        - '{name}_lag1': lagged price levels for each covariate
    """
    # Drop rows with any missing values
    df = raw_df.dropna()
    print(f"After dropping NaN: {len(df)} observations")

    # Compute log returns for response
    returns = 100.0 * np.log(df[response_col] / df[response_col].shift(1))
    returns.name = "returns"

    # Exogenous covariates: price levels (already positive)
    covariate_cols = [c for c in df.columns if c != response_col]

    # Lag covariates by 1 period
    lagged = df[covariate_cols].shift(1)
    lagged.columns = [f"{c}_lag1" for c in covariate_cols]

    # Combine and drop first row (NaN from lagging)
    processed = pd.concat([returns, lagged], axis=1).dropna()
    print(f"After lagging and dropping NaN: {len(processed)} observations")
    print(f"Date range: {processed.index[0]} to {processed.index[-1]}")

    return processed


def load_or_download(
    force_download: bool = False,
) -> pd.DataFrame:
    """
    Load processed data from disk or download if not available.

    Parameters
    ----------
    force_download : bool
        If True, re-download even if cached data exists.

    Returns
    -------
    pd.DataFrame
        Processed data ready for GARCH-X estimation.
    """
    processed_path = os.path.join(PROCESSED_DIR, "sp500_garchx_data.csv")

    if os.path.exists(processed_path) and not force_download:
        print(f"Loading cached data from {processed_path}")
        df = pd.read_csv(processed_path, index_col="date", parse_dates=True)
        return df

    print("Downloading data from Yahoo Finance...")
    raw_df = download_yfinance(TICKERS)

    # Save raw data
    raw_path = os.path.join(DATA_DIR, "sp500_raw_prices.csv")
    raw_df.to_csv(raw_path)
    print(f"Raw data saved to {raw_path}")

    # Preprocess
    processed = preprocess_data(raw_df)

    # Save processed data
    processed.to_csv(processed_path)
    print(f"Processed data saved to {processed_path}")

    return processed


if __name__ == "__main__":
    print("Downloading S&P 500 and covariate data...")
    df = load_or_download(force_download=True)
    print(f"\nProcessed data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nDescriptive statistics:")
    print(df.describe())
