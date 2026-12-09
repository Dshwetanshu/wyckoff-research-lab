"""Audience-facing explanation of the Wyckoff method."""
METHOD = """
### Read the market as a story of supply and demand

Richard Wyckoff studied how large interests build and distribute positions. Price tells us **where** the market
moved; volume helps explain the effort behind that move. The aim is to recognize a change in control, join a
developing trend, and know what evidence would invalidate the idea.

### Three laws, one framework

| Principle | What to observe | What it can tell us |
|---|---|---|
| Supply and demand | Direction, spread and closing location of price bars | Whether buyers or sellers are gaining control |
| Cause and effect | Time and activity spent in a trading range | Whether a base or distribution area may support a sustained move |
| Effort versus result | Volume compared with price progress | Whether activity confirms the move or reveals absorption and resistance |

High volume is not automatically bullish. Heavy trading with little upward progress may reveal supply; a quiet
pullback holding support can reveal that selling pressure is drying up. Interpret each observation in context.

### The market cycle

**Accumulation → Markup → Distribution → Markdown**

Accumulation is a process in which supply is absorbed. Markup begins when demand can move price upward more
freely. Distribution transfers positions to later buyers, and markdown develops when supply dominates.
A trading range alone does not tell us which process is underway; the sequence of tests and responses matters.

### From a range to a trading decision

| Event | Price and volume evidence | Interpretation |
|---|---|---|
| Spring | Price probes below support and recovers inside the range | A possible test of remaining supply; not proof on its own |
| Test | A later higher low with reduced selling activity | Supply may be diminishing |
| Sign of strength | Progress above resistance supported by demand | Buyers may be gaining control |
| Last point of support | A controlled pullback that holds the new support area | An opportunity to assess whether the breakout is durable |
| Sign of weakness | Sustained deterioration through support | The bullish thesis may need to be abandoned |

A spring is not required in every accumulation. Some ranges resolve upward without an undercut. Similarly,
a normal backup after a breakout should not automatically be mistaken for distribution.

### Applying the method

Begin with the broader trend, then examine a stock's structure and its strength relative to the market.
Identify the range before looking for an entry. Ask whether price and volume support the same interpretation,
and mark the level at which that interpretation would fail. Staying in cash is a valid decision when evidence is weak.

The standard analysis follows a simple long-or-cash approach: a recovery through support or a volume-supported
breakout identifies a long signal. A rolling window provides a consistent reference for the upper and lower
boundaries. Signal dates and the resulting position are available alongside the price chart.

### Choosing the observation window

Shorter windows respond quickly but can mistake noise for a meaningful change. Longer windows emphasize larger
structures, at the cost of later recognition. Use a horizon consistent with the intended holding period, and
compare several market conditions rather than selecting a window solely because it produced the best chart.

Price spread, relative volume and volatility help make comparisons across different stocks. A large dollar move
in a high-priced stock is not equivalent to the same move in a low-priced stock; volatility-relative thresholds
are often more useful than fixed dollar distances.

### Risk and interpretation

Define invalidation before entry and size the position so that a failed idea does not dominate the portfolio.
Allow enough room for an ordinary test, but do not confuse patience with ignoring a failed structure. A rising
trailing threshold can preserve a trend without demanding a new high every day. Closing-price thresholds and
intraday stop orders behave differently, especially when prices gap.

Wyckoff is an interpretive framework, not a guarantee of superior returns. A persistent bull trend may favor
buy-and-hold; more selective participation may be useful when strong advances alternate with deep declines.
Inspect exposure, losses and trading costs alongside performance.

### Further reading

- [The Wyckoff Method: A Tutorial — StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-analysis/wyckoff-analysis-articles/the-wyckoff-method-a-tutorial)
- [Wyckoff Stock Analysis — StockCharts](https://chartschool.stockcharts.com/table-of-contents/market-analysis/wyckoff-analysis-articles/wyckoff-stock-analysis)
- [Wyckoff Buy Strategies — StockCharts](https://articles.stockcharts.com/article/articles-wyckoff-2016-04-wyckoff-buy-strategies/)
"""

EXTENSION = """
The standard view retains the reference signal and additive-score conventions for reproducibility; its aggregate
score is the sum of signal-day returns minus one, not compounded portfolio growth. The optional comparison
addresses return timing and exit limitations, and adds trend confirmation, supply tests, volatility-based trailing
invalidation and risk-aware sizing. It compares the standard signals, the adaptive strategy and buy-and-hold
using the same next-open execution and costs. Closing thresholds do not guarantee a maximum loss across gaps.
Selected historical examples illustrate behavior rather than guarantee repeatable outperformance.
"""
