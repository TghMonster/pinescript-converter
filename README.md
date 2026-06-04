# 🔄 pinescript-converter

> **Stop LLM conversion mistakes. Convert Pine Script to Python accurately.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**pinescript-converter** is a Python package that helps you convert **TradingView Pine Script** indicators and strategies to **Python** accurately. It provides ready-to-use indicator functions, a comprehensive mapping reference, and a validator that catches common LLM conversion mistakes.

## 🎯 Why This Exists

LLMs (ChatGPT, Claude, Gemini, etc.) are **surprisingly bad** at converting Pine Script to Python. They make the same mistakes over and over:

| ❌ Common LLM Mistake | ✅ Correct Python |
|---|---|
| `df['close'][-1]` | `df['close'].shift(1)` |
| `df['close'].ewm(span=14).mean()` | `df['close'].ewm(span=14, adjust=False).mean()` |
| `(rsi > 70) and (vol > 1000)` | `(rsi > 70) & (vol > 1000)` |
| `sum(df['close'])` | `df['close'].rolling(14).sum()` |

**These mistakes can cost real money** if you're trading based on incorrectly converted strategies. This package exists to prevent that.

## 📦 What's Included

### 1. Indicator Functions (`pinescript_converter.indicators`)
50+ ready-to-use Pine Script indicator equivalents:
- **Moving Averages**: SMA, EMA, RMA, WMA, VWMA
- **Momentum**: RSI, MACD, Stochastic, CCI, MFI, ROC, Williams %R, TSI
- **Volatility**: Bollinger Bands, ATR, Donchian Channels, Keltner Channels
- **Volume**: OBV, VWAP, A/D Line, Chaikin Money Flow, Force Index
- **Trend**: ADX, PSAR, SuperTrend, Ichimoku, Aroon, Vortex, TRIX
- **Custom**: Pivot High/Low, Heikin-Ashi candles

### 2. Utility Functions (`pinescript_converter.utils`)
Pine Script built-in equivalents:
- `na()`, `nz()`, `fixnan()` — NaN handling
- `crossover()`, `crossunder()`, `cross()` — Cross detection
- `rising()`, `falling()` — Trend detection
- `highest()`, `lowest()`, `highestbars()`, `lowestbars()` — Rolling extremes
- `change()`, `roc()`, `cum()`, `dev()`, `stdev()` — Series manipulation
- `valuewhen()`, `barssince()` — Conditional lookback

### 3. Mapping Reference (`pinescript_converter.mapping`)
Complete dictionary of 180+ Pine Script → Python mappings, organized by category:
- Operators & Expressions
- Moving Averages
- Momentum Indicators
- Volatility Indicators
- Volume Indicators
- Trend Indicators
- Comparison & Conditional
- Series Manipulation
- Strategy Functions
- Input Functions
- Plotting & Display
- Color Constants
- ...and more

### 4. Code Validator (`pinescript_converter.validator`)
Automatically checks Python code for common LLM mistakes:
- ✅ Detects `close[-1]` (should be `.shift(1)`)
- ✅ Detects `ewm()` without `adjust=False`
- ✅ Detects `and`/`or`/`not` on pandas Series (should be `&`/`|`/`~`)
- ✅ Detects missing imports
- ✅ Detects Python `sum()`/`max()` misused on Series

### 5. Kilo Skill (`SKILL.md`)
A comprehensive LLM instruction guide for Kilo AI that teaches any LLM how to convert Pine Script to Python correctly.

## 🚀 Quick Start

### Installation

```bash
pip install pinescript-converter
```

### Basic Usage

```python
import pandas as pd
from pinescript_converter import sma, ema, rsi, crossover, bb, atr

# Your OHLCV data
df = pd.DataFrame({
    'open': [...],
    'high': [...],
    'low': [...],
    'close': [...],
    'volume': [...],
})

# Simple Moving Average
df['sma20'] = sma(df['close'], 20)

# Exponential Moving Average (with correct adjust=False!)
df['ema50'] = ema(df['close'], 50)

# RSI
df['rsi14'] = rsi(df['close'], 14)

# Bollinger Bands
upper, middle, lower = bb(df['close'], 20, 2.0)

# Crossover detection
buy_signal = crossover(df['sma20'], df['ema50'])
sell_signal = crossover(df['ema50'], df['sma20'])  # fast crosses below slow
```

### Validate LLM Output

```python
from pinescript_converter.validator import validate_conversion

llm_code = '''
import pandas as pd
df['prev'] = df['close'][-1]   # ❌ LLM mistake!
df['ema'] = df['close'].ewm(span=14).mean()  # ❌ missing adjust=False!
'''

issues = validate_conversion(llm_code)
for issue in issues:
    print(issue)
# Output:
# ❌ Line 3: CRITICAL: Using close[-1] — should be .shift(1)
# ❌ Line 4: CRITICAL: ewm() missing adjust=False
```

### Look Up Mappings

```python
from pinescript_converter import get_mapping, list_categories

# What's the Python equivalent of ta.crossover()?
print(get_mapping("ta.crossover(a, b)"))
# → (a > b) & (a.shift(1) <= b.shift(1))

# What categories are available?
print(list_categories())
# → ['Operators & Expressions', 'Moving Averages', 'Momentum Indicators', ...]

# Get all functions in a category
from pinescript_converter import get_category_functions
print(get_category_functions("Moving Averages"))
# → ['ta.sma(src, length)', 'ta.ema(src, length)', 'ta.rma(src, length)', ...]
```

## 📖 Complete Example: Pine Script → Python

### Pine Script (TradingView)
```pinescript
//@version=5
indicator("My MACD Strategy", overlay=true)

fast_len = input.int(12, "Fast Length")
slow_len = input.int(26, "Slow Length")
signal_len = input.int(9, "Signal Length")

[macd_line, signal_line, hist] = ta.macd(close, fast_len, slow_len, signal_len)

buy = ta.crossover(macd_line, signal_line)
sell = ta.crossunder(macd_line, signal_line)

plotshape(buy, "Buy", shape.triangleup, location.belowbar, color.green)
plotshape(sell, "Sell", shape.triangledown, location.abovebar, color.red)
```

### Python (using pinescript-converter)
```python
import pandas as pd
import ta
import matplotlib.pyplot as plt
from pinescript_converter import crossover, macd_line, macd_signal

def macd_strategy(df, fast_len=12, slow_len=26, signal_len=9):
    """Pine Script MACD Strategy — converted to Python."""
    
    # MACD (using ta library directly for full MACD)
    macd_indicator = ta.trend.MACD(
        close=df['close'],
        window_slow=slow_len,
        window_fast=fast_len,
        window_sign=signal_len
    )
    df['macd_line'] = macd_indicator.macd()
    df['signal_line'] = macd_indicator.macd_signal()
    df['histogram'] = macd_indicator.macd_diff()
    
    # ⚠️ CRITICAL: Use & not 'and' for pandas Series
    df['buy_signal'] = crossover(df['macd_line'], df['signal_line'])
    df['sell_signal'] = (
        (df['macd_line'] < df['signal_line']) & 
        (df['macd_line'].shift(1) >= df['signal_line'].shift(1))
    )
    
    return df

# Run strategy
df = pd.read_csv("AAPL_daily.csv")
result = macd_strategy(df)
print(f"Buy signals: {result['buy_signal'].sum()}")
print(f"Sell signals: {result['sell_signal'].sum()}")
```

## 🧪 Running Tests

```bash
# Install dev dependencies
pip install pinescript-converter[dev]

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_indicators.py -v
pytest tests/test_utils.py -v
pytest tests/test_validator.py -v

# With coverage
pytest tests/ -v --cov=pinescript_converter --cov-report=term-missing
```

## 📁 Project Structure

```
pinescript-converter/
├── pinescript_converter/          # Python package
│   ├── __init__.py                # Public API
│   ├── indicators.py              # 50+ Pine Script indicator equivalents
│   ├── utils.py                   # na(), nz(), crossover(), etc.
│   ├── mapping.py                 # 180+ Pine → Python mappings
│   └── validator.py               # LLM mistake detector
├── tests/                         # Test suite
│   ├── test_indicators.py         # Indicator function tests
│   ├── test_utils.py              # Utility function tests
│   └── test_validator.py          # Validator tests
├── pyproject.toml                 # Package config
├── LICENSE                        # MIT License
└── README.md                      # You are here
```

## 🔧 Dependencies

| Package | Purpose |
|---|---|
| `pandas >= 2.0` | DataFrame/Series, OHLCV data handling |
| `numpy >= 1.24` | Numerical operations |
| `ta >= 0.11.0` | Standard technical indicators (RSI, MACD, BB, etc.) |
| `ta >= 0.11.0` | Standard technical indicators |
| `pandas >= 2.0` | Series and rolling-window operations |
| `numpy >= 1.24` | Numerical operations |

## 🎓 Key Concepts

### The #1 Rule of Pine Script Conversion

**Pine Script `close[1]` = Python `df['close'].shift(1)`**

In Pine Script, `[1]` means "1 bar ago" (the PREVIOUS bar). In Python:
- `close[-1]` means "the LAST element of the array" — this is WRONG
- `close.shift(1)` means "shifted by 1 position" — this is CORRECT

```python
# Pine Script: if close > close[1]
# Python CORRECT:
condition = df['close'] > df['close'].shift(1)

# Python WRONG (LLMs do this!):
condition = df['close'] > df['close'][-1]  # ❌
```

### Series Operations

Pine Script is series-based (every operation runs on every bar). In Python, use **vectorized pandas operations**, not loops:

```python
# ❌ Slow loop (bad)
for i in range(len(df)):
    df.loc[i, 'sma'] = df['close'].iloc[max(0,i-13):i+1].mean()

# ✅ Vectorized (good)
df['sma'] = df['close'].rolling(window=14).mean()
```

### Boolean Logic

Pine Script's `and`/`or`/`not` work element-wise. Python's `and`/`or`/`not` work on single booleans:

```python
# ❌ Python `and` on Series → ValueError!
buy = (df['rsi'] > 70) and (df['volume'] > 1000)

# ✅ Use `&` for element-wise AND
buy = (df['rsi'] > 70) & (df['volume'] > 1000)
```

## 🤝 Contributing

Contributions are welcome! Areas where help is especially appreciated:
- Adding more indicator implementations
- Improving test coverage
- Adding more Pine Script → Python mappings
- Improving the validator with more mistake patterns
- Documentation improvements

## 📄 License

MIT License — see [LICENSE](LICENSE) file.

## ⚠️ Disclaimer

This package is for educational and analytical purposes. It is NOT financial advice. Always validate converted strategies on paper/demo accounts before live trading. The authors are not responsible for any financial losses.

---

**Made with ❤️ for the trading and quant community. Stop losing money to bad LLM code conversions.**
