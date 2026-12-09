"""Download real demonstration prices into the normal cache; no fabricated data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trading.market_data import load_prices
from trading.strategy import run_standard, StrategyConfig

for ticker in ['GOOGL', 'META', 'PTON', 'SNAP', 'BABA', 'NIO']:
    prices, meta = load_prices(ticker, '2020-01-01', '2025-12-31', 40)
    result = run_standard(prices, StrategyConfig(), '2020-01-01', '2025-12-31')
    print(ticker, len(prices), meta['delivery'], result['metrics'])
