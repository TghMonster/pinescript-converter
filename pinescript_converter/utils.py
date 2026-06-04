"""
Pine Script Utility Functions — Python Equivalents

Provides Python implementations of Pine Script's built-in utility functions
such as na(), nz(), crossover(), rising(), falling(), highest(), lowest(), etc.

These functions work with pandas Series and numpy arrays, matching Pine Script
behavior as closely as possible.

Important rules to remember:
- Pine Script `close[1]` = Python `.shift(1)` — NEVER use `close[-1]` (that's the last element!)
- Pine Script is series-based (vectorized), so most operations return Series
- Use `&` / `|` / `~` for element-wise boolean ops on pandas Series, NOT `and` / `or` / `not`

Usage:
    from pinescript_converter.utils import na, nz, crossover, rising, highest
    
    df['rsi'] = ta.rsi(df['close'], length=14)
    buy_signal = crossover(df['rsi'], 30)
"""

from typing import Any, Union

import numpy as np
import pandas as pd


# ============================================================================
# Missing Value / NaN Utilities
# ============================================================================

def na(value: Any) -> Any:
    """Pine Script `na(x)` equivalent.
    
    Checks if a value is NaN/None. For pandas Series, returns boolean Series.
    
    Args:
        value: Scalar, array, or Series to check.
    
    Returns:
        bool or pd.Series[bool] — True where value is NaN/None.
    
    Example:
        >>> na(float('nan'))
        True
        >>> na(pd.Series([1.0, np.nan, 3.0]))
        0    False
        1     True
        2    False
    """
    if isinstance(value, pd.Series):
        return value.isna()
    elif isinstance(value, pd.DataFrame):
        return value.isna()
    elif isinstance(value, np.ndarray):
        return pd.isna(value)
    else:
        return value is None or (
            isinstance(value, float) and bool(np.isnan(value))
        )


def nz(value: Any, replacement: Any = 0) -> Any:
    """Pine Script `nz(x, y)` equivalent.
    
    Replaces NaN values with `replacement`. If `replacement` is not provided,
    defaults to 0 (matching Pine Script behavior).
    
    Args:
        value: Scalar, Series, or array with potential NaN values.
        replacement: Value to use in place of NaN. Default 0.
    
    Returns:
        Same type as input with NaN replaced.
    
    Example:
        >>> nz(pd.Series([1.0, np.nan, 3.0]))
        0    1.0
        1    0.0
        2    3.0
        >>> nz(pd.Series([1.0, np.nan, 3.0]), -1)
        0    1.0
        1   -1.0
        2    3.0
        >>> nz(np.nan, 99)
        99
    """
    if isinstance(value, pd.Series):
        return value.fillna(replacement)
    elif isinstance(value, pd.DataFrame):
        return value.fillna(replacement)
    elif isinstance(value, np.ndarray):
        result = value.copy()
        result[np.isnan(result)] = replacement
        return result
    else:
        if value is None:
            return replacement
        if isinstance(value, float) and np.isnan(value):
            return replacement
        return value


def fixnan(value: Any, method: str = 'ffill') -> Any:
    """Pine Script `fixnan(x)` equivalent.
    
    Forward-fills NaN values, then backfills remaining NaN with 0.
    
    Args:
        value: Series or array with NaN values.
        method: Fill method — 'ffill' (forward fill, Pine default) or 'zero'.
    
    Returns:
        Series/array with NaN values filled.
    """
    if method == 'zero':
        return nz(value, 0)
    
    if isinstance(value, pd.Series):
        return value.ffill().fillna(0)
    elif isinstance(value, np.ndarray):
        s = pd.Series(value)
        return s.ffill().fillna(0).values
    else:
        return nz(value, 0)


# ============================================================================
# Crossover / Crossunder Detection
# ============================================================================

def crossover(series_a: pd.Series, series_b: Union[pd.Series, float, int]) -> pd.Series:
    """Pine Script `ta.crossover(a, b)` equivalent.
    
    Detects when `series_a` crosses ABOVE `series_b`.
    True on the bar where the cross occurs.
    
    A crossover happens when:
    - Current bar: series_a > series_b
    - Previous bar: series_a <= series_b
    
    Args:
        series_a: First series (e.g., fast MA, RSI).
        series_b: Second series or scalar threshold.
    
    Returns:
        Boolean Series — True where crossover occurs.
    
    Example:
        >>> fast_ma = close.ewm(span=10, adjust=False).mean()
        >>> slow_ma = close.ewm(span=30, adjust=False).mean()
        >>> buy = crossover(fast_ma, slow_ma)
    """
    if not isinstance(series_b, pd.Series):
        series_b = pd.Series(series_b, index=series_a.index)
    
    return (series_a > series_b) & (series_a.shift(1) <= series_b.shift(1))


def crossunder(series_a: pd.Series, series_b: Union[pd.Series, float, int]) -> pd.Series:
    """Pine Script `ta.crossunder(a, b)` equivalent.
    
    Detects when `series_a` crosses BELOW `series_b`.
    True on the bar where the cross occurs.
    
    A crossunder happens when:
    - Current bar: series_a < series_b
    - Previous bar: series_a >= series_b
    
    Args:
        series_a: First series.
        series_b: Second series or scalar threshold.
    
    Returns:
        Boolean Series — True where crossunder occurs.
    """
    if not isinstance(series_b, pd.Series):
        series_b = pd.Series(series_b, index=series_a.index)
    
    return (series_a < series_b) & (series_a.shift(1) >= series_b.shift(1))


def cross(series_a: pd.Series, series_b: Union[pd.Series, float, int]) -> pd.Series:
    """Pine Script `ta.cross(a, b)` equivalent.
    
    Detects when `series_a` crosses `series_b` in EITHER direction.
    True on the bar where any cross occurs.
    
    Args:
        series_a: First series.
        series_b: Second series or scalar threshold.
    
    Returns:
        Boolean Series — True where any cross occurs.
    """
    if not isinstance(series_b, pd.Series):
        series_b = pd.Series(series_b, index=series_a.index)
    
    return (
        ((series_a > series_b) & (series_a.shift(1) <= series_b.shift(1))) |
        ((series_a < series_b) & (series_a.shift(1) >= series_b.shift(1)))
    )


# ============================================================================
# Rising / Falling Detection
# ============================================================================

def rising(source: pd.Series, length: int = 1) -> pd.Series:
    """Pine Script `ta.rising(src, length)` equivalent.
    
    Returns True if `source` has been strictly rising for `length` bars.
    A value is "rising" if its current value > previous value.
    
    Args:
        source: Price or indicator series.
        length: Number of consecutive rising bars required. Default 1.
    
    Returns:
        Boolean Series — True for each bar where condition holds.
    
    Example:
        >>> # True if close has risen for 5 consecutive bars
        >>> rising(df['close'], 5)
    """
    is_higher = (source > source.shift(1)).astype(int)
    return is_higher.rolling(window=length).sum() == length


def falling(source: pd.Series, length: int = 1) -> pd.Series:
    """Pine Script `ta.falling(src, length)` equivalent.
    
    Returns True if `source` has been strictly falling for `length` bars.
    A value is "falling" if its current value < previous value.
    
    Args:
        source: Price or indicator series.
        length: Number of consecutive falling bars required. Default 1.
    
    Returns:
        Boolean Series — True for each bar where condition holds.
    """
    is_lower = (source < source.shift(1)).astype(int)
    return is_lower.rolling(window=length).sum() == length


# ============================================================================
# Rolling Extremes
# ============================================================================

def highest(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.highest(src, length)` equivalent.
    
    Returns the highest value of `source` over the last `length` bars.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of rolling maximums.
    
    Example:
        >>> highest_high = highest(df['high'], 20)
    """
    return source.rolling(window=length).max()


def lowest(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.lowest(src, length)` equivalent.
    
    Returns the lowest value of `source` over the last `length` bars.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of rolling minimums.
    """
    return source.rolling(window=length).min()


def highestbars(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.highestbars(src, length)` equivalent.
    
    Returns the number of bars (offset) since the highest value in `length` bars.
    Result is a negative number: -1 means 1 bar ago, etc.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of bar offsets to highest value (negative numbers).
    """
    def _highest_offset(window):
        if len(window) == 0 or window.isna().all():
            return np.nan
        # argmax returns 0-based index within window
        # We want offset from current bar: 0 = current, -1 = 1 bar ago
        return -(len(window) - 1 - np.argmax(window.values))
    
    return source.rolling(window=length).apply(_highest_offset, raw=False)


def lowestbars(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.lowestbars(src, length)` equivalent.
    
    Returns the number of bars (offset) since the lowest value in `length` bars.
    Result is a negative number: -1 means 1 bar ago, etc.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of bar offsets to lowest value (negative numbers).
    """
    def _lowest_offset(window):
        if len(window) == 0 or window.isna().all():
            return np.nan
        return -(len(window) - 1 - np.argmin(window.values))
    
    return source.rolling(window=length).apply(_lowest_offset, raw=False)


# ============================================================================
# Change / Difference
# ============================================================================

def change(source: pd.Series, length: int = 1) -> pd.Series:
    """Pine Script `ta.change(src, length)` equivalent.
    
    Returns the difference between current value and value `length` bars ago.
    Same as `source - source[length]` in Pine Script.
    
    Args:
        source: Price or indicator series.
        length: Number of bars to look back. Default 1.
    
    Returns:
        Series of differences.
    
    Example:
        >>> momentum_5 = change(df['close'], 5)
    """
    return source.diff(length)


def roc(source: pd.Series, length: int = 1) -> pd.Series:
    """Pine Script `ta.roc(src, length)` equivalent (Rate of Change).
    
    Returns the percentage change over `length` bars.
    Formula: ((source - source[length]) / source[length]) * 100
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of percentage changes.
    """
    return source.pct_change(length) * 100


# ============================================================================
# Accumulation
# ============================================================================

def cum(source: pd.Series) -> pd.Series:
    """Pine Script `ta.cum(src)` equivalent.
    
    Cumulative (running) sum of `source` from the first bar.
    
    Args:
        source: Series to accumulate.
    
    Returns:
        Series of cumulative sums.
    """
    return source.cumsum()


# ============================================================================
# Deviation
# ============================================================================

def dev(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.dev(src, length)` equivalent.
    
    Deviation from SMA: `source - ta.sma(source, length)`.
    
    Args:
        source: Price or indicator series.
        length: SMA period for the baseline.
    
    Returns:
        Series of deviations from SMA.
    """
    sma = source.rolling(window=length).mean()
    return source - sma


def stdev(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.stdev(src, length)` equivalent.
    
    Standard deviation over `length` bars.
    Note: Pine Script uses population standard deviation (ddof=0), not sample.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of rolling standard deviations.
    """
    return source.rolling(window=length).std(ddof=0)


def variance(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `ta.variance(src, length)` equivalent.
    
    Variance over `length` bars.
    
    Args:
        source: Price or indicator series.
        length: Lookback period.
    
    Returns:
        Series of rolling variances.
    """
    return source.rolling(window=length).var(ddof=0)


# ============================================================================
# Value When / Bar Since
# ============================================================================

def valuewhen(condition: pd.Series, source: pd.Series, occurrence: int = 0) -> pd.Series:
    """Pine Script `ta.valuewhen(condition, source, occurrence)` equivalent.
    
    Returns the value of `source` on the `occurrence`-th most recent bar
    where `condition` was True.
    
    occurrence=0 means most recent, occurrence=1 means second most recent, etc.
    
    Args:
        condition: Boolean Series — when True, record the source value.
        source: Series to extract values from.
        occurrence: Which occurrence to return (0 = most recent).
    
    Returns:
        Series where each bar has the value of `source` at the specified occurrence.
    
    Example:
        >>> overbought_price = valuewhen(df['rsi'] > 70, df['close'], 0)
    """
    result = pd.Series(np.nan, index=source.index)
    
    # Track the last occurrence values
    seen = []
    
    for i in range(len(source)):
        if condition.iloc[i]:
            seen.append(source.iloc[i])
        
        if len(seen) > occurrence:
            result.iloc[i] = seen[-(occurrence + 1)]
    
    return result


def barssince(condition: pd.Series) -> pd.Series:
    """Pine Script `ta.barssince(condition)` equivalent.
    
    Returns the number of bars since `condition` was last True.
    Returns 0 on the bar where condition is True.
    Returns NaN before the first True condition.
    
    Args:
        condition: Boolean Series.
    
    Returns:
        Series of bar counts since last True condition.
    
    Example:
        >>> bars_since_cross = barssince(crossover(fast_ma, slow_ma))
    """
    result = pd.Series(np.nan, index=condition.index)
    
    count = 0
    seen_true = False
    
    for i in range(len(condition)):
        if condition.iloc[i]:
            result.iloc[i] = 0
            count = 0
            seen_true = True
        elif seen_true:
            count += 1
            result.iloc[i] = count
    
    return result


# ============================================================================
# Sum over period
# ============================================================================

def sum_series(source: pd.Series, length: int) -> pd.Series:
    """Pine Script `math.sum(source, length)` equivalent.
    
    Returns the sliding sum of `source` over `length` bars.
    Note: named `sum_series` to avoid shadowing Python built-in `sum`.
    
    Args:
        source: Series to sum.
        length: Number of bars in the sum window.
    
    Returns:
        Series of rolling sums.
    """
    return source.rolling(window=length).sum()


# ============================================================================
# Boolean Helpers for Series (mirrors Pine Script's and/or/not)
# ============================================================================

# NOTE: In Pine Script, `and`, `or`, `not` work element-wise on series.
# In Python/pandas, you MUST use `&`, `|`, `~` for element-wise ops.
# These are reminders/documentation, not actual functions to use.

# Shortcut aliases for readability
cross_over = crossover   # Alias: "cross over" → crossover
cross_under = crossunder  # Alias: "cross under" → crossunder


# ============================================================================
# Pine Script `var` keyword helper
# ============================================================================

def var_init(initial_value: Any) -> Any:
    """Pine Script `var` keyword: declare variable initialized only once on first bar.
    
    In Python, this is naturally achieved by initializing a variable before
    a loop, then mutating it inside the loop. This function is a no-op reminder.
    
    Usage in Pine:
        var float myVar = 0.0
        myVar := myVar + close
    
    Equivalent Python:
        my_var = 0.0        # Initialize before loop (like `var`)
        for i in range(len(df)):
            my_var += df['close'].iloc[i]   # Mutate inside loop (like `:=`)
    
    Returns:
        The initial value unchanged.
    """
    return initial_value


__all__ = [
    # Missing value utilities
    "na",
    "nz",
    "fixnan",
    # Cross detection
    "crossover",
    "crossunder",
    "cross",
    "cross_over",
    "cross_under",
    # Rising / falling
    "rising",
    "falling",
    # Rolling extremes
    "highest",
    "lowest",
    "highestbars",
    "lowestbars",
    # Change
    "change",
    "roc",
    # Accumulation
    "cum",
    # Deviation
    "dev",
    "stdev",
    "variance",
    # Value when / bar since
    "valuewhen",
    "barssince",
    # Sum
    "sum_series",
    # Var helper
    "var_init",
]
