"""
Pine Script ↔ Python Converter

A comprehensive toolkit for converting Pine Script (TradingView) indicators,
strategies, and utilities to Python (pandas/numpy/ta).

This package provides:
- Ready-to-use indicator functions matching Pine Script's ta.* API
- Utility functions (na, nz, crossover, etc.)
- Complete function mapping reference (Pine → Python)
- LLM output validator to catch common conversion mistakes

Quick Start:
    from pinescript_converter import sma, ema, rsi, crossover
    
    df['sma20'] = sma(df['close'], 20)
    df['rsi14'] = rsi(df['close'], 14)
    buy_signal = crossover(df['sma20'], df['sma50'])

For LLM-assisted conversion, see the .kilo/skills/pinescript-converter/SKILL.md guide.
"""

# Version
__version__ = "0.1.0"
__author__ = "Kilo AI"

# ============================================================================
# Import all public API from submodules
# ============================================================================

# Indicators
from .indicators import (
    # Moving Averages
    sma,
    ema,
    rma,
    wma,
    vwma,
    # Momentum
    rsi,
    macd,
    macd_line,
    macd_signal,
    macd_histogram,
    stoch,
    stochrsi,
    cci,
    mfi,
    mom,
    roc,
    willr,
    uo,
    tsi,
    ppo,
    kvo,
    # Volatility
    bb,
    bb_upper,
    bb_middle,
    bb_lower,
    atr,
    true_range,
    donchian,
    kc,
    # Volume
    obv,
    vwap,
    ad,
    cmf,
    eom,
    fi,
    nvi,
    # Trend
    adx,
    adx_all,
    di_plus,
    di_minus,
    psar,
    supertrend,
    vortex,
    trix,
    massi,
    dpo,
    kst,
    ichimoku,
    aroon,
    # Custom
    pivot_high,
    pivot_low,
    heikin_ashi,
)

# Utilities
from .utils import (
    na,
    nz,
    fixnan,
    crossover,
    crossunder,
    cross,
    cross_over,
    cross_under,
    rising,
    falling,
    highest,
    lowest,
    highestbars,
    lowestbars,
    change,
    roc as utils_roc,  # Avoid name conflict with indicators.roc
    cum,
    dev,
    stdev,
    variance,
    valuewhen,
    barssince,
    sum_series,
    var_init,
)

# Mapping Reference
from .mapping import (
    PINE_TO_PYTHON,
    MAPPING_CATEGORIES,
    get_mapping,
    get_category_functions,
    list_categories,
)

# Validator
from .validator import (
    validate_conversion,
    check_common_mistakes,
    validate_pine_to_python,
)

# ============================================================================
# Public API (what `from pinescript_converter import *` gives)
# ============================================================================

__all__ = [
    # Package info
    "__version__",
    "__author__",
    
    # Moving Averages
    "sma",
    "ema",
    "rma",
    "wma",
    "vwma",
    
    # Momentum
    "rsi",
    "macd",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "stoch",
    "stochrsi",
    "cci",
    "mfi",
    "mom",
    "roc",
    "willr",
    "uo",
    "tsi",
    "ppo",
    "kvo",
    
    # Volatility
    "bb",
    "bb_upper",
    "bb_middle",
    "bb_lower",
    "atr",
    "true_range",
    "donchian",
    "kc",
    
    # Volume
    "obv",
    "vwap",
    "ad",
    "cmf",
    "eom",
    "fi",
    "nvi",
    
    # Trend
    "adx",
    "adx_all",
    "di_plus",
    "di_minus",
    "psar",
    "supertrend",
    "vortex",
    "trix",
    "massi",
    "dpo",
    "kst",
    "ichimoku",
    "aroon",
    
    # Custom
    "pivot_high",
    "pivot_low",
    "heikin_ashi",
    
    # Utilities
    "na",
    "nz",
    "fixnan",
    "crossover",
    "crossunder",
    "cross",
    "cross_over",
    "cross_under",
    "rising",
    "falling",
    "highest",
    "lowest",
    "highestbars",
    "lowestbars",
    "change",
    "utils_roc",
    "cum",
    "dev",
    "stdev",
    "variance",
    "valuewhen",
    "barssince",
    "sum_series",
    "var_init",
    
    # Mapping
    "PINE_TO_PYTHON",
    "MAPPING_CATEGORIES",
    "get_mapping",
    "get_category_functions",
    "list_categories",
    
    # Validator
    "validate_conversion",
    "check_common_mistakes",
    "validate_pine_to_python",
]