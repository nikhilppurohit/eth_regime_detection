"""Dependency-free Binance OHLCV downloader.

Fetches spot klines straight from the public REST endpoint
(`https://api.binance.com/api/v3/klines`) with `urllib` — no `python-binance`, no API
key. Klines are paged 1000 at a time and written in the exact schema `src/data.py`
expects: a `timestamp`-indexed CSV with open/high/low/close/volume columns.

Usage:
    python download_data.py                          # default: ETHUSDT 4h, full history
    python download_data.py --symbol ETHUSDT --interval 4h \
        --start 2017-08-17 --end 2025-12-12

The committed 4h CSV means re-downloading is optional; this script exists so the data is
reproducible without any third-party dependency.
"""

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

BASE = 'https://api.binance.com/api/v3/klines'
# Interval string -> milliseconds, to advance the paging cursor safely.
_INTERVAL_MS = {
    '1m': 60_000, '3m': 180_000, '5m': 300_000, '15m': 900_000, '30m': 1_800_000,
    '1h': 3_600_000, '2h': 7_200_000, '4h': 14_400_000, '6h': 21_600_000,
    '8h': 28_800_000, '12h': 43_200_000, '1d': 86_400_000,
}


def _to_ms(date_str):
    return int(datetime.strptime(date_str, '%Y-%m-%d')
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_klines(symbol, interval, start, end, save_dir='historical_data',
                 pause=0.25, retries=4):
    """Download [start, end] klines and write a timestamp-indexed OHLCV CSV.

    `start`/`end` are 'YYYY-MM-DD'. Returns the output path.
    """
    if interval not in _INTERVAL_MS:
        raise ValueError(f'unsupported interval {interval!r}')
    os.makedirs(save_dir, exist_ok=True)
    step = _INTERVAL_MS[interval]
    start_ms, end_ms = _to_ms(start), _to_ms(end)

    rows, cursor = [], start_ms
    print(f'Downloading {symbol} {interval} {start} -> {end} ...')
    while cursor < end_ms:
        params = urllib.parse.urlencode({
            'symbol': symbol.upper(), 'interval': interval,
            'startTime': cursor, 'endTime': end_ms, 'limit': 1000})
        url = f'{BASE}?{params}'
        batch = None
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=30) as resp:
                    batch = json.loads(resp.read())
                break
            except Exception as e:                       # transient network / rate limit
                if attempt == retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + step                     # advance past the last open time
        if len(rows) % 10000 < 1000:
            print(f'  {len(rows):,} bars '
                  f'({datetime.fromtimestamp(batch[-1][0]/1000, timezone.utc).date()})')
        time.sleep(pause)                                # be polite to the endpoint

    df = pd.DataFrame(rows, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time',
        'quote_asset_volume', 'num_trades', 'taker_buy_base', 'taker_buy_quote', 'ignore'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates('timestamp').set_index('timestamp').sort_index()
    df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]

    out = os.path.join(save_dir, f'{symbol.upper()}_{interval}_{start}_to_{end}.csv')
    df.to_csv(out)
    print(f'Saved {len(df):,} bars -> {out}  '
          f'({df.index[0].date()} .. {df.index[-1].date()})')
    return out


def main():
    ap = argparse.ArgumentParser(description='Download Binance spot OHLCV (no API key).')
    ap.add_argument('--symbol', default='ETHUSDT')
    ap.add_argument('--interval', default='4h')
    ap.add_argument('--start', default='2017-08-17')
    ap.add_argument('--end', default='2025-12-12')
    args = ap.parse_args()
    fetch_klines(args.symbol, args.interval, args.start, args.end)


if __name__ == '__main__':
    main()
