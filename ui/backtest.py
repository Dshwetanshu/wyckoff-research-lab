"""Standard strategy presentation and explicitly enabled portfolio research."""
from datetime import date
from dataclasses import asdict
import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from trading.market_data import load_prices
from trading.research import analyze
from trading.enhanced import CampaignConfig
from trading.backtest import ExecutionConfig
from ui.charts import style, price_chart
from stocks.page import render_team_backtest

CASES={
    'Custom selection': None,
    'META · assigned stock': ('META',date(2020,1,1),date(2025,12,31)),
    'META · 2025 only': ('META',date(2025,1,1),date(2025,12,31)),
    'GOOGL · professor’s original example': ('GOOGL',date(2020,1,1),date(2025,6,29)),
    'PTON · advance and prolonged decline': ('PTON',date(2020,1,1),date(2025,12,31)),
    'SNAP · repeated expansion and contraction': ('SNAP',date(2020,1,1),date(2025,12,31)),
    'BABA · recovery within a long cycle': ('BABA',date(2020,1,1),date(2025,12,31)),
    'NIO · recent cycle': ('NIO',date(2024,1,1),date(2025,12,31)),
    'GOOGL · persistent trend counterexample': ('GOOGL',date(2020,1,1),date(2025,12,31)),
}


def load_case():
    case=CASES[st.session_state['case_choice']]
    if case:
        ticker,start,end=case
        st.session_state.update(ticker_input=ticker,start_input=start,end_input=end,window_input=40)


def standard_price(result):
    # Conditions/position decisions are not claimed to be actual order fills.
    fig=price_chart({'signals':result['signals'],'fills':pd.DataFrame(columns=['Action','Date','Price'])})
    fig.data=tuple(trace for trace in fig.data if trace.name not in {'Buy fill','Sell fill'})
    entries=result['signals'][result['signals'].Event.str.contains('entry')]
    fig.add_trace(go.Scatter(x=entries.index,y=entries.Close,name='Position entry',mode='markers',
                             marker=dict(symbol='triangle-up',size=12,color='#162A3A')),row=1,col=1)
    return fig


def standard_curve(result):
    fig=go.Figure()
    for name,color in [('Wyckoff','#087F73'),('Buy & hold','#547DA5')]:
        fig.add_trace(go.Scatter(x=result['curve'].index,y=result['curve'][name]*100,name=name,
                                 line=dict(color=color,width=2.3)))
    fig.update_yaxes(title='Cumulative daily-return sum (%)',ticksuffix='%')
    return style(fig,340)


def show_standard(result):
    meta,params,m=result['market'],result['params'],result['metrics']
    st.subheader(f"{meta['ticker']} · Professor’s original Wyckoff example")
    st.caption(f"{result['signals'].index[0]:%Y-%m-%d} → {result['signals'].index[-1]:%Y-%m-%d} · "
               f"{params['window']} trading-day window · Long / cash")
    if meta.get('warning'): st.warning(meta['warning'])
    a,b,c,d=st.columns(4)
    a.metric('Wyckoff aggregate score',f"{m['Strategy score']:.2%}",help='Reference statistic: sum of daily returns × signal-day position, minus 1. Not compounded portfolio return.')
    b.metric('Buy & hold aggregate score',f"{m['Benchmark score']:.2%}",help='Same additive reference statistic for continuously held exposure. Not portfolio equity growth.')
    c.metric('Long entries',m['Entries'])
    d.metric('Time in position',f"{m['Exposure']:.1%}")
    market,signals,downloads=st.tabs(['Price & performance','Signals & position','Data & exports'])
    with market:
        st.plotly_chart(standard_price(result),width='stretch',key='standard_prices')
        st.markdown('#### Performance through time')
        st.plotly_chart(standard_curve(result),width='stretch',key='standard_curve')
        st.caption('The curve adds daily returns; the aggregate score subtracts one from the final sum. Neither is a compounded account return.')
    with signals:
        df=result['signals']
        events=df[df.Spring|df.Confirmation|df.Exit].copy()
        st.dataframe(events[['Close','Volume','Range high','Range low','Spring','Confirmation','Exit','Target','Event']],width='stretch')
        st.line_chart(df[['Target']].rename(columns={'Target':'Long position'}),height=180)
        if m['Entries']==0: st.info('No entry signal occurred after the observation window in this period.')
        st.caption('Position 1 means long; 0 means cash. Additional signals while long do not add a second position.')
    with downloads:
        st.write(f"**{meta['source']}** · {meta['delivery']}")
        st.caption(f"Data snapshot: {meta['fetched_at']} · Adjusted prices · Refresh to obtain a new snapshot.")
        a,b=st.columns(2)
        a.download_button('Download signals',result['signals'].to_csv(),f"{meta['ticker']}_signals.csv",'text/csv',width='stretch')
        b.download_button('Download performance',result['curve'].to_csv(),f"{meta['ticker']}_performance.csv",'text/csv',width='stretch')
        manifest={'parameters':params,'metrics':m,'basis':result['basis'],'market':meta}
        st.download_button('Download analysis summary',json.dumps(manifest,indent=2),f"{meta['ticker']}_analysis.json",'application/json')


def show_comparison(result):
    comparison=result['comparison']; base=comparison['standard']; enhanced=comparison['enhanced']
    capital=comparison['execution']['initial_cash']
    st.divider();st.subheader('Portfolio comparison')
    st.caption('The execution-adjusted baseline uses the original entry and exit signals. '
               'The enhanced strategy changes entries, exits and position sizes. '
               'Both use next-open fills and the same cost assumptions as buy & hold.')
    baseline_label = 'Original signals · next-open fills'
    enhanced_label = 'Enhanced · adaptive Wyckoff'
    curves=pd.DataFrame({baseline_label:base['curve'].Equity,
                         enhanced_label:enhanced['curve'].Equity,
                         'Buy & hold':base['curve']['Buy & hold']})
    fig=go.Figure()
    for name,color in [(baseline_label,'#94A3B8'),(enhanced_label,'#087F73'),('Buy & hold','#547DA5')]:
        fig.add_trace(go.Scatter(x=curves.index,y=100*(curves[name]/capital-1),name=name,line=dict(color=color,width=2.3)))
    fig.update_yaxes(title='Portfolio return (%)',ticksuffix='%')
    st.plotly_chart(style(fig,380),width='stretch',key='portfolio_comparison')
    rows=[]
    for name in curves:
        equity=curves[name]; dd=equity/equity.cummax().clip(lower=capital)-1
        trades=(base if name==baseline_label else enhanced)['metrics']['Closed trades'] if name!='Buy & hold' else None
        rows.append({'Portfolio':name,'Return':equity.iloc[-1]/capital-1,'Maximum drawdown':dd.min(),'Closed trades':trades})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',column_config={
        'Return':st.column_config.NumberColumn(format='percent'),
        'Maximum drawdown':st.column_config.NumberColumn(format='percent')})
    st.caption('Historical cases are selected illustrations, not a representative performance claim. A strong persistent trend can favor the standard approach or buy & hold.')
    trades=enhanced['trades']
    with st.expander('Adaptive trades & decision evidence'):
        if trades.empty: st.info('No executable adaptive trades under these parameters.')
        else:
            columns={name:st.column_config.NumberColumn(format='$%.2f') for name in ['Entry price','Exit price','Gross P&L','Fees','Net P&L']}
            st.dataframe(trades,hide_index=True,width='stretch',column_config=columns)
            index=st.selectbox('Inspect a trade',range(len(trades)),format_func=lambda i:f"#{i+1} · {trades.iloc[i]['Entry date']:%d %b %Y}")
            trade=trades.iloc[index]
            st.write(f"**{trade['Entry reason']}** on {trade['Signal date']:%Y-%m-%d}. "
                     f"{int(trade['Shares'])} shares entered next session at ${trade['Entry price']:.2f}. "
                     f"Exit: {trade['Exit reason']}. Net P&L: **${trade['Net P&L']:,.2f}**.")
            evidence=enhanced['signals'].loc[trade['Signal date'],['Close','Volume','Range high','Range low','ATR','Trend','Risk stop','Phase']]
            st.dataframe(evidence.map(str).to_frame('At signal close'),width='stretch')
        st.dataframe(enhanced['signals'][['Close','Trend','Risk stop','Phase','Target','Event']],width='stretch')
    with st.expander('Parameters & downloads'):
        st.json({'campaign':comparison['campaign'],'execution':comparison['execution']})
        st.caption('Risk sizing uses the closing invalidation level. It is not a guaranteed stop fill; overnight gaps may exceed the planned risk. No leverage or short positions.')
        st.download_button('Download comparison',curves.to_csv(),f"{result['market']['ticker']}_comparison.csv",'text/csv')
        st.download_button('Download adaptive trades',trades.to_csv(index=False),f"{result['market']['ticker']}_adaptive_trades.csv",'text/csv')


def render_backtest(header):
    extension=st.session_state.get('extension_enabled',False)
    header('01 / STRATEGY WORKSPACE','From market structure to measurable results.',
           'Explore price, volume and the signals that connect them. Select a stock and follow its market cycle.')
    source = st.radio('Backtest implementation', ['Course example / portfolio comparison',
                      'Fixed baseline / enhanced strategy'], horizontal=True, key='backtest_implementation')
    if source == 'Fixed baseline / enhanced strategy':
        render_team_backtest()
        return
    st.selectbox('Load a demo preset', list(CASES), key='case_choice', on_change=load_case)
    st.caption('Start with META, the assigned stock. PTON, SNAP and BABA illustrate different price cycles. '
               'The GOOGL course example reproduces the original 40-session calculation.')
    if not extension:
        st.caption('The professor’s original example is active. Open Method & Evidence to enable the portfolio comparison.')
    saved=st.session_state.get('saved_inputs',{})
    # Persist primary controls across page changes; switching research never changes the primary model.
    for key,default in [('ticker_input',saved.get('ticker',st.session_state.get('suggested_ticker','META'))),
                        ('start_input',saved.get('start',date(2020,1,1))),('end_input',saved.get('end',date(2025,12,31))),
                        ('window_input',saved.get('window',40))]:
        if key not in st.session_state: st.session_state[key]=default
    if st.session_state.pop('apply_suggested_ticker',False):
        st.session_state['ticker_input']=st.session_state['suggested_ticker']
    with st.form('backtest_controls'):
        a,b,c,d=st.columns([1.1,1.2,1.2,1])
        ticker=a.text_input('Stock ticker',key='ticker_input',help='For example GOOGL, META, AAPL')
        start=b.date_input('Start date',key='start_input',max_value=date.today())
        end=c.date_input('End date',key='end_input',max_value=date.today())
        window=d.number_input('Window · trading days',min_value=2,max_value=252,step=1,key='window_input')
        execution=None;campaign=None
        if extension:
            with st.expander('Adaptive parameters & execution'):
                a,b,c=st.columns(3)
                trend=a.number_input('Trend window',min_value=20,max_value=252,value=60,step=10)
                volume=b.number_input('Relative volume',min_value=.5,max_value=3.,value=1.1,step=.1)
                trail=c.number_input('Trailing distance · ATR',min_value=1.,max_value=10.,value=3.,step=.5)
                a,b,c=st.columns(3)
                risk=a.slider('Planned risk per campaign · %',1,10,3)
                capital=b.number_input('Starting capital · USD',min_value=100.,value=10000.,step=1000.)
                allocation=c.slider('Maximum allocation · %',5,100,95)
                a,b=st.columns(2)
                fee=a.number_input('Commission · bps per fill',min_value=0.,max_value=100.,value=5.)
                slip=b.number_input('Slippage · bps per fill',min_value=0.,max_value=100.,value=5.)
                execution=ExecutionConfig(capital,allocation/100,fee,slip,0)
                campaign=CampaignConfig(int(window),int(trend),volume,trail,risk/100)
        refresh=st.checkbox('Refresh market data',value=False)
        submitted=st.form_submit_button('Run backtest',type='primary',width='stretch')
    params={'ticker':ticker.strip().upper(),'start':str(start),'end':str(end),'window':int(window),'model':'standard'}
    if submitted:
        st.session_state['saved_inputs']={'ticker':ticker,'start':start,'end':end,'window':int(window)}
        try:
            with st.spinner('Reading the market and calculating signals…'):
                prices,meta=load_prices(ticker,start,end,int(window),refresh=refresh)
                result=analyze(prices,start,end,int(window),extension,execution,campaign)
                result.update(market=meta,params=params)
                st.session_state['backtest_result']=result
        except Exception as exc:
            st.error(str(exc) if isinstance(exc,ValueError) else 'Analysis could not complete. Please check the inputs and retry.')
    result=st.session_state.get('backtest_result')
    if result and result.get('basis')=='additive-reference':
        if result['params']!=params:
            st.info('Showing the last successful run. Press Run backtest to apply the current inputs.')
        show_standard(result)
        if extension:
            if 'comparison' in result:
                if (result['comparison']['execution']!=asdict(execution) or result['comparison']['campaign']!=asdict(campaign)):
                    st.info('Comparison uses the last successful parameter set. Run again to apply changes.')
                show_comparison(result)
            else: st.info('Run the analysis again to add the portfolio comparison.')
    else:
        st.info('Choose a stock and run your first analysis.')
        for col,title,body in zip(st.columns(3),['01 · Observe','02 · Interpret','03 · Follow'],
                                  ['Locate the price range and its volume pattern.','Look for a spring or a sign of strength.','Trace signals and long-or-cash participation over time.']):
            with col.container(border=True): st.markdown('### '+title);st.write(body)
