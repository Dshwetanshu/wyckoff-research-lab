"""Optional portfolio comparison; the standard view never calls the campaign model."""
from dataclasses import asdict
from trading.strategy import StrategyConfig, run_standard
from trading.backtest import ExecutionConfig, run_backtest
from trading.enhanced import CampaignConfig, generate_campaign


def analyze(prices, start, end, window=40, extension=False, execution=None, campaign=None):
    standard = run_standard(prices,StrategyConfig(window),start,end)
    if extension:
        execution = execution or ExecutionConfig()
        campaign = campaign or CampaignConfig(window=window,trend_window=60,trail_atr=3,volume_ratio=1.1)
        baseline = run_backtest(standard['signals'],execution)
        enhanced = run_backtest(generate_campaign(prices,campaign,start,end),execution)
        standard['comparison']={'standard':baseline,'enhanced':enhanced,'campaign':asdict(campaign),
                                'execution':asdict(execution)}
    return standard
