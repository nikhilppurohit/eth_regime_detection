"""Data loading. Corresponds to backtest_3.ipynb cell 2."""

import numpy as np
import pandas as pd


def load_ohlcv(path):
    """Load an OHLCV CSV into a timestamp-indexed DataFrame.

    Columns are lowercased and a `log_return` column is added. Matches the
    original notebook exactly: `read_csv(parse_dates=['timestamp'], index_col=...)`.
    """
    df = pd.read_csv(path, parse_dates=['timestamp'], index_col='timestamp')
    df.columns = [c.lower() for c in df.columns]
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    return df
