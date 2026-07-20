"""Data loading: OHLCV CSV -> timestamp-indexed DataFrame."""

import numpy as np
import pandas as pd


def load_ohlcv(path):
    """Load an OHLCV CSV into a timestamp-indexed DataFrame.

    Columns are lowercased and a `log_return` column is added. The expected schema
    is the one `download_data.py` writes: a `timestamp` column plus OHLCV.
    """
    df = pd.read_csv(path, parse_dates=['timestamp'], index_col='timestamp')
    df.columns = [c.lower() for c in df.columns]
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    return df
