"""Yahoo OHLCV with explicit adjustment and a local, provenance-labelled cache."""
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import pandas as pd
from trading.strategy import validate_prices

CACHE = Path(__file__).resolve().parents[1] / 'data' / 'market_cache'


def load_prices(ticker, start, end, window=40, refresh=False):
    ticker = ticker.strip().upper()
    if not re.fullmatch(r'[A-Z][A-Z0-9.\-^=]{0,14}', ticker):
        raise ValueError('Enter a valid stock ticker, for example GOOGL or META.')
    start, end = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    if start >= end:
        raise ValueError('Start date must be before end date.')
    if end > date.today():
        raise ValueError('The end date cannot be in the future.')
    if not isinstance(window, int) or not 2 <= window <= 252:
        raise ValueError('Window must be between 2 and 252 trading days.')
    warm_start = start - timedelta(days=max(365, window * 3))
    request = {'ticker': ticker, 'start': str(start), 'end': str(end), 'window': window,
               'download_start': str(warm_start), 'adjustment': 'Yahoo auto_adjust=True', 'schema': 1}
    key = sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:20]
    CACHE.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = CACHE / f'{key}.csv', CACHE / f'{key}.json'

    def cached():
        frame = pd.read_csv(data_path, index_col='Date', parse_dates=['Date'])
        frame = validate_prices(frame)
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if any(meta.get(k) != v for k, v in request.items()):
            raise ValueError('Cached request metadata does not match.')
        if sha256(data_path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError('Cached data checksum failed. Refresh market data.')
        return frame, {**meta, 'delivery': 'Local cache'}

    cache_exists = data_path.exists() and meta_path.exists()
    if cache_exists and not refresh:
        return cached()
    # A verified larger historical snapshot can serve shorter periods/windows.
    # Preserve its provenance separately from the current request.
    if not refresh and not cache_exists:
        for candidate in sorted(CACHE.glob('*.json')):
            try:
                saved = json.loads(candidate.read_text(encoding='utf-8'))
                if (saved.get('ticker') != ticker or saved.get('adjustment') != request['adjustment'] or
                        saved.get('download_start', '9999') > str(warm_start) or saved.get('end', '') < str(end)):
                    continue
                source_path = candidate.with_suffix('.csv')
                if sha256(source_path.read_bytes()).hexdigest() != saved['sha256']:
                    continue
                frame = validate_prices(pd.read_csv(source_path, index_col='Date', parse_dates=['Date']))
                subset = frame.loc[str(warm_start):str(end)]
                if len(subset.loc[str(start):str(end)]) < 2:
                    continue
                return subset, {**saved, **request, 'delivery': 'Local cache',
                                'cache_interval': [saved['download_start'], saved['end']],
                                'first_bar': str(subset.index[0].date()), 'last_bar': str(subset.index[-1].date())}
            except (ValueError, OSError, KeyError):
                continue
    try:
        import yfinance as yf
        yf.set_tz_cache_location(str(CACHE / 'yfinance'))
        frame = yf.download(ticker, start=str(warm_start), end=str(end + timedelta(days=1)),
                            auto_adjust=True, actions=False, progress=False, threads=False, timeout=20)
        if frame is None or frame.empty:
            raise ValueError('No prices were returned. Check the ticker and date range, or try again.')
        if isinstance(frame.columns, pd.MultiIndex):
            frame = frame.xs(ticker, axis=1, level=1)
        frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
        frame.index.name = 'Date'
        frame = validate_prices(frame.sort_index())
        if len(frame.loc[str(start):str(end)]) < 2:
            raise ValueError('The selected period has fewer than two available trading days.')
    except Exception as exc:
        if cache_exists:
            frame, meta = cached()
            meta['warning'] = 'Refresh failed; showing the saved data with the timestamp below.'
            return frame, meta
        raise ValueError('Market data is unavailable. Check the symbol/network and retry; no synthetic prices are substituted.') from exc
    meta = {**request, 'source': 'Yahoo Finance via yfinance',
            'fetched_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'first_bar': str(frame.index[0].date()), 'last_bar': str(frame.index[-1].date())}
    temp = data_path.with_suffix('.csv.tmp')
    frame.to_csv(temp)
    meta['sha256'] = sha256(temp.read_bytes()).hexdigest()
    temp.replace(data_path)
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return frame, {**meta, 'delivery': 'Downloaded now'}
