"""
Pine Script Technical Indicators — Python Equivalents

Provides Python implementations of Pine Script's ta.* indicator functions
using pandas, numpy, and the `ta` library.

All functions accept pandas Series and return pandas Series, matching
Pine Script's series-based execution model.

Usage:
    from pinescript_converter.indicators import sma, ema, rsi, macd, bb
    
    df['sma20'] = sma(df['close'], 20)
    df['rsi14'] = rsi(df['close'], 14)
    macd_line, signal_line, histogram = macd(df['close'], 12, 26, 9)
"""

from typing import Tuple

import numpy as np
import pandas as pd
import ta


# ============================================================================
# Moving Averages
# ============================================================================

def sma(source: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.sma(src, length)` — Simple Moving Average.
    
    Args:
        source: Price or indicator series (typically close price).
        length: SMA period. Default 14.
    
    Returns:
        Series of SMA values.
    """
    if length < 1:
        raise ValueError("length must be >= 1")
    return source.rolling(window=length).mean()


def ema(source: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.ema(src, length)` — Exponential Moving Average.
    
    IMPORTANT: Pine Script uses `adjust=False` in pandas ewm().
    Using `adjust=True` (pandas default) will produce WRONG results.
    
    Args:
        source: Price or indicator series.
        length: EMA period. Default 14.
    
    Returns:
        Series of EMA values.
    """
    return source.ewm(span=length, adjust=False).mean()


def rma(source: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.rma(src, length)` — Wilder's Moving Average (RMA).
    
    RMA is a variation of EMA used in RSI, ATR, etc.
    Uses alpha = 1/length (Wilder's smoothing).
    
    Args:
        source: Price or indicator series.
        length: RMA period.
    
    Returns:
        Series of RMA values.
    """
    return source.ewm(alpha=1.0 / length, adjust=False).mean()


def wma(source: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.wma(src, length)` — Weighted Moving Average.
    
    Args:
        source: Price or indicator series.
        length: WMA period.
    
    Returns:
        Series of WMA values.
    """
    def _weighted_mean(window):
        weights = np.arange(1, len(window) + 1)
        return np.average(window, weights=weights)
    
    return source.rolling(window=length).apply(_weighted_mean, raw=True)


def vwma(source: pd.Series, volume: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.vwma(src, length)` — Volume-Weighted Moving Average.
    
    Args:
        source: Price series.
        volume: Volume series.
        length: VWMA period.
    
    Returns:
        Series of VWMA values.
    """
    pv = source * volume
    return pv.rolling(window=length).sum() / volume.rolling(window=length).sum()


# ============================================================================
# Momentum Indicators
# ============================================================================

def rsi(source: pd.Series, length: int = 14) -> pd.Series:
    """Pine Script `ta.rsi(src, length)` — Relative Strength Index.
    
    Args:
        source: Price series (typically close).
        length: RSI period. Default 14.
    
    Returns:
        Series of RSI values (0-100).
    """
    return ta.momentum.RSIIndicator(close=source, window=length).rsi()


def macd(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Pine Script `ta.macd(src, fast, slow, signal)` — MACD.
    
    Returns:
        Tuple of (macd_line, signal_line, histogram)
        - macd_line = ema(fast) - ema(slow)
        - signal_line = ema(macd_line, signal)
        - histogram = macd_line - signal_line
    """
    macd_indicator = ta.trend.MACD(
        close=source,
        window_slow=slow,
        window_fast=fast,
        window_sign=signal
    )
    return (
        macd_indicator.macd(),
        macd_indicator.macd_signal(),
        macd_indicator.macd_diff()
    )


def macd_line(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.Series:
    """Pine Script `ta.macd(src, fast, slow, signal)` — MACD line only."""
    return macd(source, fast, slow, signal)[0]


def macd_signal(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.Series:
    """Pine Script MACD signal line only."""
    return macd(source, fast, slow, signal)[1]


def macd_histogram(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> pd.Series:
    """Pine Script MACD histogram only."""
    return macd(source, fast, slow, signal)[2]


def stoch(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k_period: int = 14,
    d_period: int = 3,
    smooth: int = 3
) -> Tuple[pd.Series, pd.Series]:
    """Pine Script `ta.stoch(src, high, low, length)` — Stochastic Oscillator.
    
    Returns:
        Tuple of (%K, %D)
    """
    stoch_indicator = ta.momentum.StochasticOscillator(
        high=high,
        low=low,
        close=close,
        window=k_period,
        smooth_window=smooth
    )
    k = stoch_indicator.stoch()
    d = k.rolling(window=d_period).mean()
    return k, d


def stochrsi(
    source: pd.Series,
    length: int = 14,
    smooth_k: int = 3,
    smooth_d: int = 3
) -> Tuple[pd.Series, pd.Series]:
    """Pine Script `ta.stochrsi(src, length)` — Stochastic RSI.
    
    Returns:
        Tuple of (stoch_rsi_k, stoch_rsi_d)
    """
    indicator = ta.momentum.StochRSIIndicator(
        close=source,
        window=length,
        smooth1=smooth_k,
        smooth2=smooth_d
    )
    return indicator.stochrsi_k(), indicator.stochrsi_d()


def cci(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 20
) -> pd.Series:
    """Pine Script `ta.cci(src, length)` — Commodity Channel Index."""
    return ta.trend.CCIIndicator(
        high=high, low=low, close=close, window=length
    ).cci()


def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.mfi(src, length)` — Money Flow Index."""
    return ta.volume.MFIIndicator(
        high=high, low=low, close=close, volume=volume, window=length
    ).money_flow_index()


def mom(source: pd.Series, length: int = 10) -> pd.Series:
    """Pine Script `ta.mom(src, length)` — Momentum.
    
    Returns: source - source[length]
    """
    return source.diff(length)


def roc(source: pd.Series, length: int = 10) -> pd.Series:
    """Pine Script `ta.roc(src, length)` — Rate of Change (percentage)."""
    return ta.momentum.ROCIndicator(close=source, window=length).roc()


def willr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.willr(length)` — Williams %R."""
    return ta.momentum.WilliamsRIndicator(
        high=high, low=low, close=close, lbp=length
    ).williams_r()


def uo(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    fast: int = 7,
    mid: int = 14,
    slow: int = 28
) -> pd.Series:
    """Pine Script `ta.uo(fast, mid, slow)` — Ultimate Oscillator."""
    return ta.momentum.UltimateOscillator(
        high=high, low=low, close=close,
        window1=fast, window2=mid, window3=slow
    ).ultimate_oscillator()


def tsi(
    source: pd.Series,
    long: int = 25,
    short: int = 13
) -> pd.Series:
    """Pine Script `ta.tsi(src, short, long)` — True Strength Index."""
    return ta.momentum.TSIIndicator(
        close=source, window_slow=long, window_fast=short
    ).tsi()


def ppo(
    source: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Percentage Price Oscillator (PPO) — MACD expressed as percentage."""
    indicator = ta.momentum.PercentagePriceOscillator(
        close=source, window_slow=slow, window_fast=fast, window_sign=signal
    )
    return indicator.ppo(), indicator.ppo_signal(), indicator.ppo_hist()


def kvo(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    fast: int = 34,
    slow: int = 55
) -> pd.Series:
    """Klinger Volume Oscillator."""
    return ta.volume.KlingerVolumeOscillator(
        high=high, low=low, close=close, volume=volume,
        window_fast=fast, window_slow=slow
    ).kvo()


# ============================================================================
# Volatility Indicators
# ============================================================================

def bb(
    source: pd.Series,
    length: int = 20,
    mult: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Pine Script `ta.bb(src, length, mult)` — Bollinger Bands.
    
    Returns:
        Tuple of (upper_band, middle_band, lower_band)
    """
    indicator = ta.volatility.BollingerBands(
        close=source, window=length, window_dev=mult
    )
    return (
        indicator.bollinger_hband(),
        indicator.bollinger_mavg(),
        indicator.bollinger_lband()
    )


def bb_upper(source: pd.Series, length: int = 20, mult: float = 2.0) -> pd.Series:
    """Bollinger Band upper band only."""
    return bb(source, length, mult)[0]


def bb_middle(source: pd.Series, length: int = 20, mult: float = 2.0) -> pd.Series:
    """Bollinger Band middle band (SMA) only."""
    return bb(source, length, mult)[1]


def bb_lower(source: pd.Series, length: int = 20, mult: float = 2.0) -> pd.Series:
    """Bollinger Band lower band only."""
    return bb(source, length, mult)[2]


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.atr(length)` — Average True Range."""
    return ta.volatility.AverageTrueRange(
        high=high, low=low, close=close, window=length
    ).average_true_range()


def true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series
) -> pd.Series:
    """Pine Script `ta.tr` — True Range (single-bar)."""
    # TR = max(high-low, |high-prev_close|, |low-prev_close|)
    prev_close = close.shift(1)
    h_l = high - low
    h_pc = (high - prev_close).abs()
    l_pc = (low - prev_close).abs()
    return pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)


def donchian(
    high: pd.Series,
    low: pd.Series,
    length: int = 20
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Pine Script `ta.donchian(length)` — Donchian Channels.
    
    Returns:
        Tuple of (upper, middle, lower)
    """
    indicator = ta.volatility.DonchianChannel(
        high=high, low=low, close=high, window=length  # close param unused
    )
    return (
        indicator.donchian_channel_hband(),
        indicator.donchian_channel_mband(),
        indicator.donchian_channel_lband()
    )


def kc(
    source: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 20,
    mult: float = 2.0
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Pine Script `ta.kc(src, length, mult)` — Keltner Channels.
    
    Returns:
        Tuple of (upper, middle, lower)
    """
    indicator = ta.volatility.KeltnerChannel(
        high=high, low=low, close=close, window=length, window_atr=length,
        original_version=False, multiplier=mult
    )
    return (
        indicator.keltner_channel_hband(),
        indicator.keltner_channel_mband(),
        indicator.keltner_channel_lband()
    )


# ============================================================================
# Volume Indicators
# ============================================================================

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """Pine Script `ta.obv` — On-Balance Volume."""
    return ta.volume.OnBalanceVolumeIndicator(
        close=close, volume=volume
    ).on_balance_volume()


def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series
) -> pd.Series:
    """Pine Script `ta.vwap` — Volume-Weighted Average Price.
    
    Simple implementation: cumulative (close * volume) / cumulative volume
    """
    # Classic VWAP resets daily, but this is the simple version
    typical_price = (high + low + close) / 3
    return (typical_price * volume).cumsum() / volume.cumsum()


def ad(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series
) -> pd.Series:
    """Pine Script `ta.adi` — Accumulation/Distribution Line."""
    return ta.volume.AccDistIndexIndicator(
        high=high, low=low, close=close, volume=volume
    ).acc_dist_index()


def cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    length: int = 20
) -> pd.Series:
    """Chaikin Money Flow."""
    return ta.volume.ChaikinMoneyFlowIndicator(
        high=high, low=low, close=close, volume=volume, window=length
    ).chaikin_money_flow()


def eom(
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    length: int = 14
) -> pd.Series:
    """Ease of Movement."""
    return ta.volume.EaseOfMovementIndicator(
        high=high, low=low, volume=volume, window=length
    ).ease_of_movement()


def fi(
    close: pd.Series,
    volume: pd.Series,
    length: int = 13
) -> pd.Series:
    """Force Index."""
    return ta.volume.ForceIndexIndicator(
        close=close, volume=volume, window=length
    ).force_index()


def nvi(
    close: pd.Series,
    volume: pd.Series
) -> pd.Series:
    """Negative Volume Index."""
    return ta.volume.NegativeVolumeIndexIndicator(
        close=close, volume=volume
    ).negative_volume_index()


# ============================================================================
# Trend Indicators
# ============================================================================

def adx(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.adx(length)` — Average Directional Index."""
    return ta.trend.ADXIndicator(
        high=high, low=low, close=close, window=length
    ).adx()


def adx_all(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Pine Script ADX with DI+/DI-.
    
    Returns:
        Tuple of (adx, di_plus, di_minus)
    """
    indicator = ta.trend.ADXIndicator(
        high=high, low=low, close=close, window=length
    )
    return indicator.adx(), indicator.adx_pos(), indicator.adx_neg()


def di_plus(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.diplus(length)` — Directional Indicator (+DI)."""
    return ta.trend.ADXIndicator(
        high=high, low=low, close=close, window=length
    ).adx_pos()


def di_minus(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> pd.Series:
    """Pine Script `ta.diminus(length)` — Directional Indicator (-DI)."""
    return ta.trend.ADXIndicator(
        high=high, low=low, close=close, window=length
    ).adx_neg()


def psar(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series = None,
    acceleration: float = 0.02,
    maximum: float = 0.2
) -> pd.Series:
    """Pine Script `ta.psar(start, inc, max)` — Parabolic SAR.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series. Uses the high/low midpoint when omitted.
    """
    if close is None:
        close = (high + low) / 2.0
    return ta.trend.PSARIndicator(
        high=high, low=low, close=close,
        step=acceleration, max_step=maximum
    ).psar()


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 10,
    multiplier: float = 3.0
) -> pd.Series:
    """Pine Script `ta.supertrend(factor, atrPeriod)` — SuperTrend.
    
    Returns:
        Series of SuperTrend values.
    """
    if length < 1:
        raise ValueError("length must be >= 1")

    atr_values = atr(high, low, close, length)
    midpoint = (high + low) / 2.0
    basic_upper = midpoint + multiplier * atr_values
    basic_lower = midpoint - multiplier * atr_values
    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    result = pd.Series(np.nan, index=close.index, dtype=float)

    first_valid = atr_values.first_valid_index()
    if first_valid is None:
        return result

    first_pos = close.index.get_loc(first_valid)
    result.iloc[first_pos] = final_upper.iloc[first_pos]

    for i in range(first_pos + 1, len(close)):
        if (
            basic_upper.iloc[i] < final_upper.iloc[i - 1]
            or close.iloc[i - 1] > final_upper.iloc[i - 1]
        ):
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = final_upper.iloc[i - 1]

        if (
            basic_lower.iloc[i] > final_lower.iloc[i - 1]
            or close.iloc[i - 1] < final_lower.iloc[i - 1]
        ):
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = final_lower.iloc[i - 1]

        if result.iloc[i - 1] == final_upper.iloc[i - 1]:
            result.iloc[i] = (
                final_upper.iloc[i]
                if close.iloc[i] <= final_upper.iloc[i]
                else final_lower.iloc[i]
            )
        else:
            result.iloc[i] = (
                final_lower.iloc[i]
                if close.iloc[i] >= final_lower.iloc[i]
                else final_upper.iloc[i]
            )

    return result


def vortex(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    length: int = 14
) -> Tuple[pd.Series, pd.Series]:
    """Vortex Indicator.
    
    Returns:
        Tuple of (vortex_plus, vortex_minus)
    """
    indicator = ta.trend.VortexIndicator(
        high=high, low=low, close=close, window=length
    )
    return indicator.vortex_indicator_pos(), indicator.vortex_indicator_neg()


def trix(source: pd.Series, length: int = 15) -> pd.Series:
    """TRIX Indicator (triple-smoothed EMA rate of change)."""
    return ta.trend.TRIXIndicator(
        close=source, window=length
    ).trix()


def massi(
    high: pd.Series,
    low: pd.Series,
    length_fast: int = 9,
    length_slow: int = 25
) -> pd.Series:
    """Mass Index."""
    return ta.trend.MassIndex(
        high=high, low=low, window_fast=length_fast, window_slow=length_slow
    ).mass_index()


def dpo(source: pd.Series, length: int = 20) -> pd.Series:
    """Detrended Price Oscillator."""
    return ta.trend.DPOIndicator(close=source, window=length).dpo()


def kst(
    source: pd.Series,
    roc1: int = 10, roc2: int = 15, roc3: int = 20, roc4: int = 30,
    sma1: int = 10, sma2: int = 10, sma3: int = 10, sma4: int = 15,
    signal: int = 9
) -> Tuple[pd.Series, pd.Series]:
    """KST Oscillator (Know Sure Thing).
    
    Returns:
        Tuple of (kst_line, signal_line)
    """
    indicator = ta.trend.KSTIndicator(
        close=source,
        roc1=roc1, roc2=roc2, roc3=roc3, roc4=roc4,
        window1=sma1, window2=sma2, window3=sma3, window4=sma4,
        nsig=signal
    )
    return indicator.kst(), indicator.kst_sig()


def ichimoku(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    tenkan_period: int = 9,
    kijun_period: int = 26,
    senkou_span_b_period: int = 52
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Pine Script Ichimoku Cloud.

    Args:
        high: High price series.
        low: Low price series.
        close: Close price series (used for Chikou Span).

    Returns:
        Tuple of (tenkan_sen, kijun_sen, senkou_span_a, senkou_span_b, chikou_span)
    """
    indicator = ta.trend.IchimokuIndicator(
        high=high, low=low,
        window1=tenkan_period, window2=kijun_period, window3=senkou_span_b_period,
        visual=False
    )
    return (
        indicator.ichimoku_conversion_line(),
        indicator.ichimoku_base_line(),
        indicator.ichimoku_a(),
        indicator.ichimoku_b(),
        close.shift(-kijun_period)  # Chikou Span simplified
    )


def aroon(
    high: pd.Series,
    low: pd.Series,
    length: int = 25
) -> Tuple[pd.Series, pd.Series]:
    """Aroon Indicator.
    
    Returns:
        Tuple of (aroon_up, aroon_down)
    """
    indicator = ta.trend.AroonIndicator(
        high=high, low=low, window=length
    )
    return indicator.aroon_up(), indicator.aroon_down()


# ============================================================================
# Custom Common Indicators (not in ta library)
# ============================================================================

def pivot_high(source: pd.Series, left_bars: int, right_bars: int) -> pd.Series:
    """Pine Script `ta.pivothigh(src, left, right)` — Pivot High detection.
    
    A pivot high is a bar whose high is higher than `left_bars` bars
    before it AND `right_bars` bars after it.
    
    Args:
        source: High price series.
        left_bars: Bars to the left to check.
        right_bars: Bars to the right to check.
    
    Returns:
        Series with pivot high values (NaN where no pivot).
    """
    pivot = pd.Series(np.nan, index=source.index)
    
    for i in range(left_bars, len(source) - right_bars):
        current = source.iloc[i]
        left_window = source.iloc[i - left_bars:i]
        right_window = source.iloc[i + 1:i + right_bars + 1]
        
        if current > left_window.max() and current > right_window.max():
            pivot.iloc[i] = current
    
    return pivot


def pivot_low(source: pd.Series, left_bars: int, right_bars: int) -> pd.Series:
    """Pine Script `ta.pivotlow(src, left, right)` — Pivot Low detection.
    
    Args:
        source: Low price series.
        left_bars: Bars to the left to check.
        right_bars: Bars to the right to check.
    
    Returns:
        Series with pivot low values (NaN where no pivot).
    """
    pivot = pd.Series(np.nan, index=source.index)
    
    for i in range(left_bars, len(source) - right_bars):
        current = source.iloc[i]
        left_window = source.iloc[i - left_bars:i]
        right_window = source.iloc[i + 1:i + right_bars + 1]
        
        if current < left_window.min() and current < right_window.min():
            pivot.iloc[i] = current
    
    return pivot


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Pine Script Heikin-Ashi candle calculation.
    
    Args:
        df: DataFrame with columns 'open', 'high', 'low', 'close'.
    
    Returns:
        DataFrame with Heikin-Ashi OHLC columns.
    """
    ha_close = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    ha_open = pd.Series(np.nan, index=df.index, dtype=float)
    ha_open.iloc[0] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2

    for i in range(1, len(df)):
        ha_open.iloc[i] = (ha_open.iloc[i - 1] + ha_close.iloc[i - 1]) / 2

    ha = pd.DataFrame({"open": ha_open, "close": ha_close}, index=df.index)
    ha['high'] = pd.concat([
        df['high'],
        ha_open,
        ha_close,
    ], axis=1).max(axis=1)

    ha['low'] = pd.concat([
        df['low'],
        ha_open,
        ha_close,
    ], axis=1).min(axis=1)

    return ha


__all__ = [
    # Moving Averages
    "sma", "ema", "rma", "wma", "vwma",
    # Momentum
    "rsi", "macd", "macd_line", "macd_signal", "macd_histogram",
    "stoch", "stochrsi", "cci", "mfi", "mom", "roc",
    "willr", "uo", "tsi", "ppo", "kvo",
    # Volatility
    "bb", "bb_upper", "bb_middle", "bb_lower",
    "atr", "true_range", "donchian", "kc",
    # Volume
    "obv", "vwap", "ad", "cmf", "eom", "fi", "nvi",
    # Trend
    "adx", "adx_all", "di_plus", "di_minus",
    "psar", "supertrend", "vortex", "trix", "massi",
    "dpo", "kst", "ichimoku", "aroon",
    # Custom
    "pivot_high", "pivot_low", "heikin_ashi",
]
