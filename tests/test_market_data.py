import pandas as pd
import pytest
import yfinance
from trading import market_data
from tests.test_trading import bars


def test_download_end_inclusive_cache_and_refresh_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(market_data, 'CACHE', tmp_path)
    requested = {}
    def download(ticker, **kwargs):
        requested.update(kwargs)
        return bars([10,11,12,13,14])
    monkeypatch.setattr(yfinance, 'download', download)
    frame, meta = market_data.load_prices('META','2024-01-01','2024-01-05',3)
    assert requested['end'] == '2024-01-06'
    assert requested['auto_adjust'] is True
    assert meta['delivery'] == 'Downloaded now'
    def broken(*args, **kwargs): raise RuntimeError('Network failure')
    monkeypatch.setattr(yfinance,'download',broken)
    cached, metadata = market_data.load_prices('META','2024-01-01','2024-01-05',3)
    pd.testing.assert_frame_equal(frame,cached,check_freq=False)
    assert metadata['delivery'] == 'Local cache'
    _, metadata = market_data.load_prices('META','2024-01-01','2024-01-05',3,refresh=True)
    assert 'warning' in metadata
    with pytest.raises(ValueError): market_data.load_prices('GOOG','2024-01-01','2024-01-05',3)


@pytest.mark.parametrize('symbol,start,end', [('bad/path','2024-01-01','2024-01-05'),('META','2024-02-01','2024-01-01'),('META','2024-01-01','2099-01-01')])
def test_bad_request(symbol,start,end):
    with pytest.raises(ValueError): market_data.load_prices(symbol,start,end)
