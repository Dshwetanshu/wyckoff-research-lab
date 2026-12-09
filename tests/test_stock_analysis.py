import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from trading.forecast import ASSETS, evaluate_2025
from stocks.page import score_team_2025
from ui.stock_analysis import team_forecast


def test_held_out_close_cannot_change_its_own_forecast():
    closes = pd.read_csv(ASSETS / 'meta_close.csv', index_col='Date', parse_dates=['Date'])['Close']
    with np.load(ASSETS / 'meta_close_lstm.npz', allow_pickle=False) as weights:
        original = evaluate_2025(closes, weights)
        changed = closes.copy()
        date = original.index[100]
        changed.loc[date] += 25
        altered = evaluate_2025(changed, weights)
    columns = ['LSTM forecast', 'Previous close']
    pd.testing.assert_frame_equal(original.loc[:date, columns], altered.loc[:date, columns])
    assert altered['Previous close'].iloc[101] == pytest.approx(changed.loc[date])


def test_stock_analysis_scores_frozen_checkpoint_on_same_sessions():
    app = AppTest.from_file(str(ASSETS.parents[1] / 'app.py'), default_timeout=60).run()
    app.sidebar.radio[0].set_value('Stock Analysis').run()
    assert not app.exception
    assert {item.label: item.value for item in app.metric} == {
        'LSTM RMSE': '$16.4871', 'Previous-close RMSE': '$15.0778', 'Trading days': '250'
    }
    dates = app.dataframe[0].value.index
    assert dates.is_unique and (dates[0], dates[-1]) == (pd.Timestamp('2025-01-02'), pd.Timestamp('2025-12-31'))


def test_team_split_preserves_full_history_and_counts_2025_entries():
    summary, entries = score_team_2025('META')
    result = summary.set_index('Strategy')
    assert result.loc['Team fixed baseline', '2025 return (%)'] == pytest.approx(27.1103, abs=.0001)
    assert result.loc['Team enhanced strategy', '2025 return (%)'] == pytest.approx(-11.4325, abs=.0001)
    assert result['Buy & hold (%)'].to_list() == pytest.approx([13.0931, 13.0931], abs=.0001)
    assert result['2025 entries'].to_list() == [10, 3]
    assert entries['Team enhanced strategy']['Entry Date'].dt.strftime('%Y-%m-%d').to_list() == [
        '2025-03-07', '2025-06-27', '2025-10-03']


def test_archived_team_forecast_and_benchmark_cover_same_dates():
    daily, config = team_forecast()
    assert len(daily) == config['test_days'] == 250
    assert daily.iloc[0]['Previous close'] == pytest.approx(582.170776)
    errors = daily[['LSTM forecast', 'Previous close']].sub(daily['Actual close'], axis=0)
    assert errors.notna().all().all()
    assert errors.pow(2).mean().pow(.5).to_list() == pytest.approx([15.0176, 15.0778], abs=.0001)
