"""Causal Wyckoff-inspired campaigns: supply test, strength, structural invalidation."""
from dataclasses import dataclass
import math
import numpy as np
from trading.strategy import select_period


@dataclass(frozen=True)
class CampaignConfig:
    window: int = 40
    trend_window: int = 60
    volume_ratio: float = 1.1
    trail_atr: float = 3.0
    risk_fraction: float = .03
    test_days: int = 10
    max_range_width: float = .6

    def __post_init__(self):
        if not 2 <= self.window <= 252 or not 20 <= self.trend_window <= 252:
            raise ValueError('Invalid range/trend window.')
        if not all(math.isfinite(x) for x in [self.volume_ratio,self.trail_atr,self.risk_fraction,self.max_range_width]):
            raise ValueError('Parameters must be finite.')
        if not .5 <= self.volume_ratio <= 3 or not 1 <= self.trail_atr <= 10 or not 0 < self.risk_fraction <= .1:
            raise ValueError('Invalid campaign risk or confirmation parameters.')
        if not 1 <= self.test_days <= 30 or not .05 <= self.max_range_width <= 2:
            raise ValueError('Invalid test window or range width.')


def generate_campaign(prices, config=CampaignConfig(), start=None, end=None):
    """Closing thresholds fill next open, not intraday stops. No future bars/shorting.

    Spring freezes support/low/volume; later higher-low lower-volume test may enter.
    SOS needs positive intermediate trend and volume. LPS allows a lower-volume retest.
    Frozen structural support and a ratcheting ATR threshold replace range-high exits.
    Execution risk-caps shares using Risk stop and Risk fraction on the signal bar.
    """
    df = select_period(prices,start,end)
    w=config.window
    df['Range high']=df.Close.shift(1).rolling(w).max()
    df['Range low']=df.Close.shift(1).rolling(w).min()
    df['Average volume']=df.Volume.shift(1).rolling(w).mean()
    previous=df.Close.shift(1)
    tr=np.maximum(df.High-df.Low,np.maximum(abs(df.High-previous),abs(df.Low-previous)))
    df['ATR']=tr.rolling(14).mean()
    df['Trend']=df.Close.rolling(config.trend_window).mean()
    slope=df.Trend.diff(10)
    range_width=(df['Range high']-df['Range low'])/df['Range low']
    df['Spring']=(df.Low<df['Range low'])&(df.Close>df['Range low'])&(df.Volume>df['Average volume'])&(range_width<=config.max_range_width)
    df['Confirmation']=(df.Close>df['Range high'])&(df.Volume>config.volume_ratio*df['Average volume'])
    targets=[];events=[];stops=[];phases=[]
    direction=0; stop=np.nan; peak=0.; support=np.nan
    spring=None; sos=None; cooldown=-1
    for i,(_,r) in enumerate(df.iterrows()):
        event='';phase='Observing'
        ready=np.isfinite(r.ATR) and np.isfinite(r.Trend) and np.isfinite(r['Range high'])
        trend_ok=ready and r.Close>r.Trend and slope.iloc[i]>0
        if direction:
            if r.Close<stop:
                direction=0;event='Campaign invalidated';phase='Cash';cooldown=i+3
                spring=None;sos=None
            else:
                peak=max(peak,r.Close)
                stop=max(stop,peak-config.trail_atr*r.ATR,support-.5*r.ATR)
                phase='Markup'
        else:
            if spring and (i-spring['i']>config.test_days or r.Close<spring['low']): spring=None
            if sos and (i-sos['i']>config.test_days or r.Close<sos['level']-2*r.ATR): sos=None
            if ready and i>cooldown:
                spring_test=(spring is not None and i>spring['i'] and r.Low>spring['low'] and
                             r.Low<=spring['support']+r.ATR and r.Close>spring['support'] and
                             r.Volume<spring['volume'] and r.Close>previous.iloc[i] and trend_ok)
                lps_test=(sos is not None and i>sos['i'] and r.Low<=sos['level']+r.ATR and
                          r.Close>sos['level'] and r.Volume<df['Average volume'].iloc[i] and
                          r.Close>previous.iloc[i] and trend_ok)
                strength=bool(r.Confirmation and trend_ok and range_width.iloc[i]<=config.max_range_width)
                if spring_test or lps_test or strength:
                    support=spring['low'] if spring_test else (sos['level'] if lps_test else r['Range high'])
                    stop=max(support-.5*r.ATR,r.Close-config.trail_atr*r.ATR)
                    if stop<r.Close:
                        direction=1;peak=r.Close;phase='Markup'
                        event='Spring test entry' if spring_test else ('LPS entry' if lps_test else 'Sign of strength entry')
                        spring=None;sos=None
                else:
                    if r.Spring: spring={'i':i,'low':r.Low,'support':r['Range low'],'volume':r.Volume}
                    if r.Confirmation: sos={'i':i,'level':r['Range high']}
                    phase='Testing supply' if spring else ('Waiting for backup' if sos else 'Observing')
        targets.append(direction);events.append(event);stops.append(stop if direction else np.nan);phases.append(phase)
    df['Target']=targets;df['Event']=events;df['Risk stop']=stops
    df['Risk fraction']=config.risk_fraction;df['Phase']=phases
    return df
