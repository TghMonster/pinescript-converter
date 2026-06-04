"""
Pine Script → Python Function Mapping Reference

Complete dictionary mapping Pine Script built-in functions to their
Python (pandas/numpy/ta) equivalents. Organized by category.

Usage:
    from pinescript_converter.mapping import PINE_TO_PYTHON
    
    pine_func = "ta.sma"
    python_code = PINE_TO_PYTHON.get(pine_func, "// unknown mapping")
"""

from typing import Dict, List

# ============================================================================
# Complete Pine Script → Python Mapping
# ============================================================================

PINE_TO_PYTHON: Dict[str, str] = {

    # ================================================================
    # === OPERATORS & EXPRESSIONS ===
    # ================================================================
    "close[1]": "df['close'].shift(1)",
    "open[1]": "df['open'].shift(1)",
    "high[1]": "df['high'].shift(1)",
    "low[1]": "df['low'].shift(1)",
    "volume[1]": "df['volume'].shift(1)",
    "src[offset]": "src.shift(offset)",
    "x ? a : b": "numpy.where(x, a, b) if array-like, else a if x else b",
    "and operator": "&",
    "or operator": "|",
    "not operator": "~",
    "==": "==",
    "!=": "!=",
    ">": ">",
    "<": "<",
    ">=": ">=",
    "<=": "<=",
    ":=": "=",

    # ================================================================
    # === BUILT-IN FUNCTIONS ===
    # ================================================================
    "na(x)": "pd.isna(x)",
    "nz(x)": "x.fillna(0) if isinstance(x, pd.Series) else (0 if pd.isna(x) else x)",
    "nz(x, y)": "x.fillna(y) if isinstance(x, pd.Series) else (y if pd.isna(x) else x)",
    "fixnan(x)": "x.fillna(method='ffill').fillna(0)",
    "math.abs(x)": "abs(x) or x.abs() for Series",
    "math.max(a, b, ...)": "pd.concat([a, b, ...], axis=1).max(axis=1) for Series; max(a, b, ...) for scalars",
    "math.min(a, b, ...)": "pd.concat([a, b, ...], axis=1).min(axis=1) for Series; min(a, b, ...) for scalars",
    "math.round(x, n)": "round(x, n) or x.round(n) for Series",
    "math.sqrt(x)": "numpy.sqrt(x)",
    "math.pow(x, y)": "x ** y or numpy.power(x, y)",
    "math.log(x)": "numpy.log(x)",
    "math.log10(x)": "numpy.log10(x)",
    "math.exp(x)": "numpy.exp(x)",
    "math.sin(x)": "numpy.sin(x)",
    "math.cos(x)": "numpy.cos(x)",
    "math.tan(x)": "numpy.tan(x)",
    "math.atan(x)": "numpy.arctan(x)",

    # ================================================================
    # === MOVING AVERAGES ===
    # ================================================================
    "ta.sma(src, length)": "src.rolling(window=length).mean()",
    "ta.ema(src, length)": "src.ewm(span=length, adjust=False).mean()",
    "ta.rma(src, length)": "ta.rma(src, length=length)",
    "ta.wma(src, length)": "src.rolling(window=length).apply(lambda x: numpy.average(x, weights=range(1, length+1)))",
    "ta.vwma(src, length)": "(src * volume).rolling(length).sum() / volume.rolling(length).sum()",
    "ta.alma(src, length, offset, sigma)": "ta.alma(close=src, window=length, offset=offset, sigma=sigma)",
    "ta.swma(src)": "src.ewm(alpha=1/4, adjust=False).mean()",

    # ================================================================
    # === MOMENTUM INDICATORS ===
    # ================================================================
    "ta.rsi(src, length)": "ta.rsi(src, length=length)",
    "ta.macd(src, fast, slow, signal)": "ema_fast=src.ewm(span=fast).mean(); ema_slow=src.ewm(span=slow).mean(); macd_line=ema_fast-ema_slow; signal_line=macd_line.ewm(span=signal).mean(); histogram=macd_line-signal_line",
    "ta.stoch(src, high, low, length)": "ta.stoch(high=high, low=low, close=src, k=length, d=3, smooth_k=3)",
    "ta.stochrsi(src, length)": "ta.stochrsi(close=src, window=length)",
    "ta.cci(src, length)": "ta.cci(high=high, low=low, close=src, window=length)",
    "ta.mfi(src, length)": "ta.mfi(high=high, low=low, close=close, volume=volume, window=length)",
    "ta.mom(src, length)": "src.diff(length)",
    "ta.roc(src, length)": "src.pct_change(length) * 100",
    "ta.willr(length)": "ta.willr(high=high, low=low, close=close, lbp=length)",
    "ta.uo(fast, mid, slow)": "ta.uo(high=high, low=low, close=close, s=fast, m=mid, len=slow)",
    "ta.tsi(src, short, long)": "ta.tsi(close=src, window_slow=long, window_fast=short)",

    # ================================================================
    # === VOLATILITY INDICATORS ===
    # ================================================================
    "ta.bb(src, length, mult)": "ta.bbands(close=src, window=length, window_dev=mult)",
    "ta.atr(length)": "ta.atr(high=high, low=low, close=close, window=length)",
    "ta.tr": "ta.true_range(high=high, low=low, close=close)",
    "ta.stdev(src, length)": "src.rolling(window=length).std(ddof=0)",
    "ta.variance(src, length)": "src.rolling(window=length).var(ddof=0)",

    # ================================================================
    # === VOLUME INDICATORS ===
    # ================================================================
    "ta.obv": "ta.obv(close=close, volume=volume)",
    "ta.vwap": "(df['close'] * df['volume']).cumsum() / df['volume'].cumsum()",
    "ta.adi": "ta.adi(high=high, low=low, close=close, volume=volume)",

    # ================================================================
    # === TREND INDICATORS ===
    # ================================================================
    "ta.supertrend(factor, atrPeriod)": "pandas_ta.supertrend(high=high, low=low, close=close, length=atrPeriod, multiplier=factor)",
    "ta.adx(length)": "ta.adx(high=high, low=low, close=close, window=length)",
    "ta.adx(dilen, adxlen)": "ta.adx(high=high, low=low, close=close, window=dilen); ADX line = .ewm(span=adxlen).mean()",
    "ta.diplus(length)": "ta.adx(high=high, low=low, close=close, window=length); return DI+ column",
    "ta.diminus(length)": "ta.adx(high=high, low=low, close=close, window=length); return DI- column",
    "ta.psar(start, inc, max)": "ta.psar(high=high, low=low, close=close, step=inc, max_step=max)",
    "ta.kc(src, length, mult)": "middle=src.ewm(span=length,adjust=False).mean(); range=ta.atr(high=high,low=low,close=src,window=length); upper=middle+mult*range; lower=middle-mult*range",
    "ta.donchian(length)": "ta.donchian(high=high, low=low, close=close, window=length)",

    # ================================================================
    # === COMPARISON & CONDITIONAL ===
    # ================================================================
    "ta.crossover(a, b)": "(a > b) & (a.shift(1) <= b.shift(1))",
    "ta.crossunder(a, b)": "(a < b) & (a.shift(1) >= b.shift(1))",
    "ta.cross(a, b)": "((a > b) & (a.shift(1) <= b.shift(1))) | ((a < b) & (a.shift(1) >= b.shift(1)))",

    # ================================================================
    # === SERIES MANIPULATION ===
    # ================================================================
    "ta.rising(src, length)": "(src.diff() > 0).rolling(window=length).sum() == length",
    "ta.falling(src, length)": "(src.diff() < 0).rolling(window=length).sum() == length",
    "ta.highest(src, length)": "src.rolling(window=length).max()",
    "ta.lowest(src, length)": "src.rolling(window=length).min()",
    "ta.highestbars(src, length)": "src.rolling(window=length).apply(lambda x: length - 1 - x.values.argmax())",
    "ta.lowestbars(src, length)": "src.rolling(window=length).apply(lambda x: length - 1 - x.values.argmin())",
    "ta.change(src, length)": "src.diff(length)",
    "ta.change(src)": "src.diff()",
    "ta.cum(src)": "src.cumsum()",
    "ta.dev(src, length)": "src - src.rolling(window=length).mean()",
    "ta.valuewhen(condition, source, occurrence)": "source[condition].iloc[-(occurrence+1)] for scalar; complex rolling logic for Series",
    "ta.barssince(condition)": "(~condition).astype(int).groupby(condition.cumsum()).cumsum().shift(1)",

    # ================================================================
    # === ARRAY OPERATIONS ===
    # ================================================================
    "array.new<T>(size, init)": "[init] * size",
    "array.push(id, val)": "list.append(val)",
    "array.get(id, index)": "list[index]",
    "array.set(id, index, val)": "list[index] = val",
    "array.size(id)": "len(list)",
    "array.pop(id)": "list.pop()",
    "array.shift(id)": "list.pop(0)",
    "array.unshift(id, val)": "list.insert(0, val)",
    "array.clear(id)": "list.clear()",
    "array.sum(id)": "sum(list)",
    "array.avg(id)": "sum(list) / len(list) if list else float('nan')",
    "array.min(id)": "min(list)",
    "array.max(id)": "max(list)",
    "array.stdev(id)": "numpy.std(list)",

    # ================================================================
    # === STRING OPERATIONS ===
    # ================================================================
    "str.tostring(x)": "str(x)",
    "str.tonumber(s)": "float(s) or int(s)",
    "str.length(s)": "len(s)",
    "str.contains(s, sub)": "sub in s",
    "str.replace_all(s, target, replacement)": "s.replace(target, replacement)",

    # ================================================================
    # === TIME FUNCTIONS ===
    # ================================================================
    "time": "datetime.now()",
    "timenow": "datetime.now().time()",
    "year": "datetime.now().year or pd.Timestamp.now().year",
    "month": "datetime.now().month",
    "dayofmonth": "datetime.now().day",
    "dayofweek": "datetime.now().weekday()",
    "hour": "datetime.now().hour",
    "minute": "datetime.now().minute",
    "second": "datetime.now().second",
    "timestamp()": "context-dependent; use pd.Timestamp or datetime",
    "time_close": "df.index",

    # ================================================================
    # === STRATEGY FUNCTIONS ===
    # ================================================================
    "strategy.entry(id, direction, qty, limit, stop, ...)": "Custom: use exchange API or backtesting framework to place orders",
    "strategy.exit(id, from_entry, profit, loss, ...)": "Custom: set take-profit / stop-loss on existing order",
    "strategy.close(id, comment)": "Custom: close position",
    "strategy.cancel(id)": "Custom: cancel pending order",
    "strategy.order(id, direction, qty, limit, stop, ...)": "Custom: place limit/stop order",
    "strategy.position_size": "Track `position` variable",
    "strategy.position_avg_price": "Track `entry_price` variable",
    "strategy.openprofit": "(current_price - entry_price) * position_size",
    "strategy.closedtrades": "Track in backtesting loop",

    # ================================================================
    # === INPUT FUNCTIONS ===
    # ================================================================
    "input(defval, title, ...)": "Convert to Python function parameter with default value",
    "input.int(defval, title, minval, maxval, ...)": "param_name: int = defval",
    "input.float(defval, title, minval, maxval, ...)": "param_name: float = defval",
    "input.bool(defval, title)": "param_name: bool = defval",
    "input.string(defval, title, options)": "param_name: str = defval",
    "input.color(defval, title)": "param_name: str = defval",
    "input.session(defval, title)": "param_name: str = defval",
    "input.source(defval, title)": "param_name: pd.Series",
    "input.timeframe(defval, title)": "param_name: str = defval",
    "input.symbol(defval, title)": "param_name: str = defval",
    "input.price(defval, title)": "param_name: str = defval",

    # ================================================================
    # === PLOTTING & DISPLAY ===
    # ================================================================
    "plot(series, title, color, linewidth, style, ...)": "plt.plot(df.index, series, label=title, color=color, linewidth=linewidth)",
    "plotshape(series, title, style, location, color, ...)": "plt.scatter(x, y, marker=style, color=color)",
    "plotchar(series, title, char, location, color, ...)": "plt.annotate(char, (x, y), color=color)",
    "plotarrow(series, title, ...)": "plt.arrow() or custom arrow drawing",
    "hline(price, title, color, linestyle, linewidth, ...)": "plt.axhline(y=price, label=title, color=color, linestyle=linestyle, linewidth=linewidth)",
    "fill(plot1, plot2, color, title, transp, ...)": "plt.fill_between(df.index, series1, series2, color=color, alpha=(100-transp)/100)",
    "bgcolor(color, transp, title, ...)": "Add background shading via ax.axvspan or similar",
    "barcolor(color, ...)": "Custom bar coloring in mplfinance",
    "alert(message, freq)": "print(message) or logging",

    # ================================================================
    # === COLOR CONSTANTS ===
    # ================================================================
    "color.red": "'red' or '#FF0000'",
    "color.green": "'green' or '#00FF00'",
    "color.blue": "'blue' or '#0000FF'",
    "color.yellow": "'yellow' or '#FFFF00'",
    "color.orange": "'orange' or '#FFA500'",
    "color.white": "'white' or '#FFFFFF'",
    "color.black": "'black' or '#000000'",
    "color.gray": "'gray' or '#808080'",
    "color.lime": "'lime' or '#00FF00'",
    "color.aqua": "'aqua' or '#00FFFF'",
    "color.fuchsia": "'fuchsia' or '#FF00FF'",
    "color.maroon": "'maroon' or '#800000'",
    "color.navy": "'navy' or '#000080'",
    "color.purple": "'purple' or '#800080'",
    "color.silver": "'silver' or '#C0C0C0'",
    "color.teal": "'teal' or '#008080'",

    # ================================================================
    # === LABELS & LINES ===
    # ================================================================
    "label.new(x, y, text, color, style, ...)": "plt.annotate(text, (x, y), ...)",
    "label.delete(id)": "Track label objects and remove",
    "line.new(x1, y1, x2, y2, color, width, style, ...)": "plt.plot([x1, x2], [y1, y2], color=color, linewidth=width)",
    "line.delete(id)": "Track line objects and remove",

    # ================================================================
    # === DATA FETCHING (request.*) ===
    # ================================================================
    "request.security(symbol, timeframe, expression, ...)": "Fetch data via yfinance/ccxt/API; then apply expression",
    "request.security_lower_tf(symbol, timeframe, expression, ...)": "Fetch lower timeframe data; aggregate as needed",
    "request.dividends(symbol, field, ...)": "Fetch dividend data from financial data API",
    "request.earnings(symbol, field, ...)": "Fetch earnings data from financial data API",

    # ================================================================
    # === SESSION & TIME FILTERING ===
    # ================================================================
    "time(timeframe, session, timezone)": "pd.Series(df.index), filter by session string",
    "session.ismarket": "Check if current time is within market hours",
    "session.isfirstbar": "df.index == df.index[0]",
    "session.islastbar": "df.index == df.index[-1]",

    # ================================================================
    # === TYPE CASTING ===
    # ================================================================
    "int(x)": "int(x)",
    "float(x)": "float(x)",
    "bool(x)": "bool(x)",
    "string(x)": "str(x)",
    "color(r, g, b, a)": "(r/255, g/255, b/255, a/100) as matplotlib RGBA or hex string",

    # ================================================================
    # === SERIES INFO ===
    # ================================================================
    "bar_index": "range(len(df)) or numpy.arange(len(df))",
    "barstate.isfirst": "bar is df.index[0]",
    "barstate.islast": "bar is df.index[-1]",
    "barstate.ishistory": "True for historical bars in backtest",
    "barstate.isrealtime": "True for current/realtime bar",
    "barstate.isnew": "True when new bar is first tick",
    "barstate.isconfirmed": "True when bar is confirmed/closed",

    # ================================================================
    # === RANDOM ===
    # ================================================================
    "math.random(min, max)": "numpy.random.uniform(min, max)",

}

# ============================================================================
# Category organization for easier lookup
# ============================================================================

MAPPING_CATEGORIES: Dict[str, List[str]] = {
    "Operators & Expressions": [
        "close[1]", "open[1]", "high[1]", "low[1]", "volume[1]",
        "src[offset]", "x ? a : b", "and operator", "or operator", "not operator",
        "==", "!=", ">", "<", ">=", "<=", ":="
    ],
    "Built-in Functions": [
        "na(x)", "nz(x)", "nz(x, y)", "fixnan(x)",
        "math.abs(x)", "math.max(a, b, ...)", "math.min(a, b, ...)",
        "math.round(x, n)", "math.sqrt(x)", "math.pow(x, y)",
        "math.log(x)", "math.log10(x)", "math.exp(x)",
        "math.sin(x)", "math.cos(x)", "math.tan(x)", "math.atan(x)"
    ],
    "Moving Averages": [
        "ta.sma(src, length)", "ta.ema(src, length)", "ta.rma(src, length)",
        "ta.wma(src, length)", "ta.vwma(src, length)", "ta.alma(src, length, offset, sigma)",
        "ta.swma(src)"
    ],
    "Momentum Indicators": [
        "ta.rsi(src, length)", "ta.macd(src, fast, slow, signal)",
        "ta.stoch(src, high, low, length)", "ta.stochrsi(src, length)",
        "ta.cci(src, length)", "ta.mfi(src, length)",
        "ta.mom(src, length)", "ta.roc(src, length)",
        "ta.willr(length)", "ta.uo(fast, mid, slow)", "ta.tsi(src, short, long)"
    ],
    "Volatility Indicators": [
        "ta.bb(src, length, mult)", "ta.atr(length)", "ta.tr",
        "ta.stdev(src, length)", "ta.variance(src, length)"
    ],
    "Volume Indicators": [
        "ta.obv", "ta.vwap", "ta.vwma(src, length)", "ta.adi"
    ],
    "Trend Indicators": [
        "ta.supertrend(factor, atrPeriod)", "ta.adx(length)", "ta.adx(dilen, adxlen)",
        "ta.diplus(length)", "ta.diminus(length)",
        "ta.psar(start, inc, max)", "ta.kc(src, length, mult)", "ta.donchian(length)"
    ],
    "Comparison & Conditional": [
        "ta.crossover(a, b)", "ta.crossunder(a, b)", "ta.cross(a, b)"
    ],
    "Series Manipulation": [
        "ta.rising(src, length)", "ta.falling(src, length)",
        "ta.highest(src, length)", "ta.lowest(src, length)",
        "ta.highestbars(src, length)", "ta.lowestbars(src, length)",
        "ta.change(src, length)", "ta.change(src)",
        "ta.cum(src)", "ta.dev(src, length)",
        "ta.valuewhen(condition, source, occurrence)", "ta.barssince(condition)"
    ],
    "Array Operations": [
        "array.new<T>(size, init)", "array.push(id, val)", "array.get(id, index)",
        "array.set(id, index, val)", "array.size(id)",
        "array.pop(id)", "array.shift(id)", "array.unshift(id, val)",
        "array.clear(id)", "array.sum(id)", "array.avg(id)",
        "array.min(id)", "array.max(id)", "array.stdev(id)"
    ],
    "String Operations": [
        "str.tostring(x)", "str.tonumber(s)", "str.length(s)",
        "str.contains(s, sub)", "str.replace_all(s, target, replacement)"
    ],
    "Time Functions": [
        "time", "timenow", "year", "month", "dayofmonth", "dayofweek",
        "hour", "minute", "second", "timestamp()", "time_close"
    ],
    "Strategy Functions": [
        "strategy.entry(id, direction, qty, limit, stop, ...)",
        "strategy.exit(id, from_entry, profit, loss, ...)",
        "strategy.close(id, comment)", "strategy.cancel(id)",
        "strategy.order(id, direction, qty, limit, stop, ...)",
        "strategy.position_size", "strategy.position_avg_price",
        "strategy.openprofit", "strategy.closedtrades"
    ],
    "Input Functions": [
        "input(defval, title, ...)", "input.int(defval, title, minval, maxval, ...)",
        "input.float(defval, title, minval, maxval, ...)",
        "input.bool(defval, title)", "input.string(defval, title, options)",
        "input.color(defval, title)", "input.session(defval, title)",
        "input.source(defval, title)", "input.timeframe(defval, title)",
        "input.symbol(defval, title)", "input.price(defval, title)"
    ],
    "Plotting & Display": [
        "plot(series, title, color, linewidth, style, ...)",
        "plotshape(series, title, style, location, color, ...)",
        "plotchar(series, title, char, location, color, ...)",
        "plotarrow(series, title, ...)",
        "hline(price, title, color, linestyle, linewidth, ...)",
        "fill(plot1, plot2, color, title, transp, ...)",
        "bgcolor(color, transp, title, ...)", "barcolor(color, ...)",
        "alert(message, freq)"
    ],
    "Color Constants": [
        "color.red", "color.green", "color.blue", "color.yellow",
        "color.orange", "color.white", "color.black", "color.gray",
        "color.lime", "color.aqua", "color.fuchsia", "color.maroon",
        "color.navy", "color.purple", "color.silver", "color.teal"
    ],
    "Labels & Lines": [
        "label.new(x, y, text, color, style, ...)", "label.delete(id)",
        "line.new(x1, y1, x2, y2, color, width, style, ...)", "line.delete(id)"
    ],
    "Data Fetching (request.*)": [
        "request.security(symbol, timeframe, expression, ...)",
        "request.security_lower_tf(symbol, timeframe, expression, ...)",
        "request.dividends(symbol, field, ...)", "request.earnings(symbol, field, ...)"
    ],
    "Session & Time Filtering": [
        "time(timeframe, session, timezone)", "session.ismarket",
        "session.isfirstbar", "session.islastbar"
    ],
    "Type Casting": [
        "int(x)", "float(x)", "bool(x)", "string(x)", "color(r, g, b, a)"
    ],
    "Series Info": [
        "bar_index", "barstate.isfirst", "barstate.islast",
        "barstate.ishistory", "barstate.isrealtime",
        "barstate.isnew", "barstate.isconfirmed"
    ],
    "Random": [
        "math.random(min, max)"
    ],
}


def get_mapping(pine_function: str) -> str:
    """Get the Python equivalent for a Pine Script function.
    
    Args:
        pine_function: Pine Script function name (e.g., 'ta.sma', 'na(x)')
    
    Returns:
        Python code string, or a helpful error message if not found.
    """
    if pine_function in PINE_TO_PYTHON:
        return PINE_TO_PYTHON[pine_function]
    
    suggestions = [k for k in PINE_TO_PYTHON if pine_function.split('(')[0] in k]
    if suggestions:
        return f"// Exact match not found. Did you mean: {', '.join(suggestions[:3])}?"
    
    return f"// No mapping found for '{pine_function}'"


def get_category_functions(category: str) -> List[str]:
    """Get all Pine Script functions in a given category.
    
    Args:
        category: Category name from MAPPING_CATEGORIES keys.
    
    Returns:
        List of Pine Script function names in that category.
    """
    return MAPPING_CATEGORIES.get(category, [])


def list_categories() -> List[str]:
    """Get all available mapping categories."""
    return list(MAPPING_CATEGORIES.keys())


__all__ = [
    "PINE_TO_PYTHON",
    "MAPPING_CATEGORIES",
    "get_mapping",
    "get_category_functions",
    "list_categories",
]
