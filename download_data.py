import os
import pandas as pd
from binance.client import Client
from datetime import datetime
import time

class BinanceHistoricalDownloader:
    def __init__(self, token: str, interval: str, start_date: str, end_date: str, save_dir="historical_data"):
        self.token = token.upper()
        self.interval = interval
        self.start_date = start_date
        self.end_date = end_date
        self.save_dir = save_dir
        self.client = Client()

        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def download_to_csv(self):
        print(f"📥 Downloading {self.token} data from {self.start_date} to {self.end_date} at interval {self.interval}...")

        klines = self.client.get_historical_klines(
            symbol=self.token,
            interval=self.interval,
            start_str=self.start_date,
            end_str=self.end_date
        )

        df = pd.DataFrame(klines, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'num_trades',
            'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
        ])

        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('timestamp', inplace=True)

        df = df[['open', 'high', 'low', 'close', 'volume']].astype(float)

        filename = os.path.join(self.save_dir, f"{self.token}_{self.interval}_{self.start_date}_to_{self.end_date}.csv")
        df.to_csv(filename)
        print(f"✅ Data saved to {filename}")

#example
if __name__ == "__main__":
    downloader = BinanceHistoricalDownloader(
        token="ETHUSDT",
        interval=Client.KLINE_INTERVAL_1HOUR,
        start_date="2024-12-12",
        end_date="2025-12-12"
    )
    downloader.download_to_csv()