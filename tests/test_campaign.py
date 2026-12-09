from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from trading.enhanced import CampaignConfig,generate_campaign
from trading.research import analyze
from trading.strategy import run_standard,StrategyConfig
from trading.backtest import run_backtest,ExecutionConfig
from tests.test_trading import bars,ledger_signals


def campaign_bars():
    # An established rising trend, a volume-backed SOS, then a failed campaign.
    closes=list(np.linspace(90,100,65))+[104,105,108,107,115,114,113,98,97,96]
    volumes=[100]*65+[250,100,110,80,150,100,100,200,100,100]
    return bars(closes,volumes)


def test_campaign_breakout_trail_and_exit_have_causal_timing():
    s=generate_campaign(campaign_bars(),CampaignConfig(window=20,trend_window=20))
    assert s.iloc[65].Event=='Sign of strength entry'
    assert s.iloc[65].Target==1
    exits=s[s.Event=='Campaign invalidated']
    assert len(exits)==1
    segment=s.loc[s.index[65]:exits.index[0]].iloc[:-1]
    assert (segment['Risk stop'].diff().dropna()>=0).all()
    r=run_backtest(s)
    assert r['trades'].iloc[0]['Entry date']==s.index[66]
    assert r['trades'].iloc[0]['Exit date']>exits.index[0]
    assert (r['trades'].Direction=='Long').all()


def test_higher_low_lower_volume_spring_test_entry():
    p=bars(list(np.linspace(90,100,65))+[99.5,100.,101.], [100]*65+[250,80,100])
    p.loc[p.index[65],'Low']=95.
    p.loc[p.index[66],'Low']=96.5
    s=generate_campaign(p,CampaignConfig(window=20,trend_window=20))
    assert s.iloc[65].Spring
    assert s.iloc[65].Target==0
    assert s.iloc[66].Event=='Spring test entry'
    assert s.iloc[66].Target==1


def test_future_prices_cannot_rewrite_campaign_decisions():
    prices=campaign_bars();changed=prices.copy()
    changed.iloc[70:,:4]*=3
    a=generate_campaign(prices,CampaignConfig(window=20,trend_window=20))
    b=generate_campaign(changed,CampaignConfig(window=20,trend_window=20))
    pd.testing.assert_frame_equal(a.iloc[:70],b.iloc[:70])


def test_risk_budget_caps_shares_and_gap_below_threshold_cancels():
    s=ledger_signals(bars([100,100,100]),[1,1,1])
    s['Risk stop']=90.;s['Risk fraction']=.02
    r=run_backtest(s,ExecutionConfig(10000,1,0,0,0))
    assert r['trades'].iloc[0].Shares==20
    s.loc[s.index[1],['Open','Low']]=[80,79]
    assert run_backtest(s,ExecutionConfig(10000,1,0,0,0))['trades'].empty


def test_extension_off_never_calls_campaign(monkeypatch):
    import trading.research as research
    def forbidden(*a,**k): raise AssertionError('Campaign called with research off')
    monkeypatch.setattr(research,'generate_campaign',forbidden)
    r=research.analyze(campaign_bars(),None,None,20,extension=False)
    assert 'comparison' not in r


def test_comparison_has_equal_benchmark_costs_and_base_does_not_change():
    p=campaign_bars()
    base=analyze(p,None,None,20)
    both=analyze(p,None,None,20,True,campaign=CampaignConfig(window=20,trend_window=20))
    pd.testing.assert_frame_equal(base['curve'],both['curve'])
    assert base['metrics']==both['metrics']
    c=both['comparison']
    pd.testing.assert_series_equal(c['standard']['curve']['Buy & hold'],c['enhanced']['curve']['Buy & hold'])


def test_reference_arithmetic_and_original_exit_are_retained():
    p=bars([10,11,12,13,11,10,15],[100,100,100,200,100,100,200])
    r=run_standard(p,StrategyConfig(3))
    expected=p.Close.pct_change().fillna(0)*r['signals'].Target
    assert r['metrics']['Strategy score']==pytest.approx(expected.sum()-1)
    pd.testing.assert_series_equal(r['curve'].Wyckoff,expected.cumsum(),check_names=False)
    assert not r['signals'].Exit.any()


@pytest.mark.parametrize('kwargs',[{'risk_fraction':0},{'trail_atr':float('nan')},{'volume_ratio':4},{'trend_window':5}])
def test_campaign_invalid_config(kwargs):
    with pytest.raises(ValueError): CampaignConfig(**kwargs)
