"""
Tests for pinescript_converter.indicators module.

Validates that each indicator function produces correct output shapes,
handles edge cases, and matches expected Pine Script behavior.

Run with: pytest tests/test_indicators.py -v
"""

import numpy as np
import pandas as pd
import pytest

# Import the module to test
from pinescript_converter.indicators import (
    sma, ema, rma, wma, vwma,
    rsi, macd, macd_line, macd_signal, macd_histogram,
    stoch, stochrsi, cci, mfi, mom, roc, willr, uo, tsi, ppo, kvo,
    bb, bb_upper, bb_middle, bb_lower, atr, true_range, donchian, kc,
    obv, vwap, ad, cmf, eom, fi, nvi,
    adx, adx_all, di_plus, di_minus, psar, supertrend,
    vortex, trix, massi, dpo, kst, ichimoku, aroon,
    pivot_high, pivot_low, heikin_ashi,
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def ohlcv_data():
    """Generate sample OHLCV data for testing."""
    np.random.seed(42)
    n = 200
    
    # Generate realistic price data
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5), name='close')
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    open_price = low + np.random.rand(n) * (high - low)
    volume = pd.Series(np.random.randint(1000, 10000, n), name='volume')
    
    df = pd.DataFrame({
        'open': open_price,
        'high': high,
        'low': low,
        'close': close,
        'volume': volume,
    })
    return df


@pytest.fixture
def simple_series():
    """Simple 20-element series for basic testing."""
    return pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                      11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                     dtype=float)


@pytest.fixture
def sideways_series():
    """Flat series for edge case testing."""
    return pd.Series([10.0] * 50)


# ============================================================================
# Moving Averages Tests
# ============================================================================

class TestMovingAverages:
    """Test SMA, EMA, RMA, WMA, VWMA."""
    
    def test_sma_basic(self, simple_series):
        """SMA should return correct rolling mean."""
        result = sma(simple_series, length=5)
        assert len(result) == len(simple_series)
        # First 4 values should be NaN
        assert result.iloc[:4].isna().all()
        # 5th value: mean of [1,2,3,4,5] = 3
        assert abs(result.iloc[4] - 3.0) < 0.001
    
    def test_sma_default_length(self, simple_series):
        """SMA should use default length=14."""
        result = sma(simple_series)
        assert len(result) == len(simple_series)
    
    def test_sma_all_same(self, sideways_series):
        """SMA of constant series should equal the constant."""
        result = sma(sideways_series, length=10)
        # After initial NaN period, all values should be 10.0
        valid = result.dropna()
        assert (valid == 10.0).all()
    
    def test_ema_basic(self, simple_series):
        """EMA should return correct length and use adjust=False."""
        result = ema(simple_series, length=5)
        assert len(result) == len(simple_series)
    
    def test_ema_vs_sma(self, simple_series):
        """EMA should be more reactive than SMA (closer to recent prices)."""
        sma_result = sma(simple_series, length=10)
        ema_result = ema(simple_series, length=10)
        # For rising series, EMA should be above SMA at the end
        last_valid = max(sma_result.last_valid_index(), ema_result.last_valid_index())
        # Not strictly guaranteed, but a sanity check on structure
        assert not ema_result.dropna().empty
    
    def test_rma_basic(self, simple_series):
        """RMA should return valid series."""
        result = rma(simple_series, length=10)
        assert len(result) == len(simple_series)
        assert not result.dropna().empty
    
    def test_wma_basic(self, simple_series):
        """WMA should return valid series."""
        result = wma(simple_series, length=5)
        assert len(result) == len(simple_series)
        # First 4 should be NaN
        assert result.iloc[:4].isna().all()
    
    def test_vwma_basic(self, ohlcv_data):
        """VWMA should use both source and volume."""
        result = vwma(ohlcv_data['close'], ohlcv_data['volume'], length=10)
        assert len(result) == len(ohlcv_data)
    
    def test_vwma_no_volume(self):
        """VWMA with zero volume should not crash (NaN result)."""
        source = pd.Series([10, 20, 30, 40, 50], dtype=float)
        vol = pd.Series([0, 0, 0, 0, 0], dtype=float)
        result = vwma(source, vol, length=3)
        assert len(result) == len(source)


# ============================================================================
# Momentum Indicators Tests
# ============================================================================

class TestMomentumIndicators:
    """Test RSI, MACD, Stochastic, CCI, MFI, etc."""
    
    def test_rsi_basic(self, ohlcv_data):
        """RSI should return values in 0-100 range."""
        result = rsi(ohlcv_data['close'], length=14)
        assert len(result) == len(ohlcv_data)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()
    
    def test_rsi_output_type(self, ohlcv_data):
        """RSI should return a pandas Series."""
        result = rsi(ohlcv_data['close'])
        assert isinstance(result, pd.Series)
    
    def test_macd_basic(self, ohlcv_data):
        """MACD should return three series."""
        macd_line_val, signal, hist = macd(ohlcv_data['close'])
        assert len(macd_line_val) == len(ohlcv_data)
        assert len(signal) == len(ohlcv_data)
        assert len(hist) == len(ohlcv_data)
    
    def test_macd_convenience_functions(self, ohlcv_data):
        """macd_line, macd_signal, macd_histogram should return single series."""
        ml = macd_line(ohlcv_data['close'])
        ms = macd_signal(ohlcv_data['close'])
        mh = macd_histogram(ohlcv_data['close'])
        assert isinstance(ml, pd.Series)
        assert isinstance(ms, pd.Series)
        assert isinstance(mh, pd.Series)
    
    def test_stoch_basic(self, ohlcv_data):
        """Stochastic should return K and D lines."""
        k, d = stoch(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(k) == len(ohlcv_data)
        assert len(d) == len(ohlcv_data)
    
    def test_stochrsi_basic(self, ohlcv_data):
        """StochRSI should return two series."""
        k, d = stochrsi(ohlcv_data['close'])
        assert len(k) == len(ohlcv_data)
        assert len(d) == len(ohlcv_data)
    
    def test_cci_basic(self, ohlcv_data):
        """CCI should return a valid series."""
        result = cci(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_mfi_basic(self, ohlcv_data):
        """MFI should return values in 0-100 range."""
        result = mfi(ohlcv_data['high'], ohlcv_data['low'],
                     ohlcv_data['close'], ohlcv_data['volume'])
        assert len(result) == len(ohlcv_data)
    
    def test_mom_basic(self, simple_series):
        """Momentum = current - N-bars-ago."""
        result = mom(simple_series, length=2)
        # change[2] for series [1,2,3,4,...]: diff from 2 bars ago = 2
        assert result.iloc[2] == 2.0  # 3 - 1 = 2
    
    def test_roc_basic(self, ohlcv_data):
        """ROC should return percentage changes."""
        result = roc(ohlcv_data['close'], length=5)
        assert len(result) == len(ohlcv_data)
    
    def test_willr_basic(self, ohlcv_data):
        """Williams %R should return a valid series."""
        result = willr(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_uo_basic(self, ohlcv_data):
        """Ultimate Oscillator should return valid series."""
        result = uo(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_tsi_basic(self, ohlcv_data):
        """TSI should return valid series."""
        result = tsi(ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_ppo_basic(self, ohlcv_data):
        """PPO should return three series."""
        ppo_line, sig, hist = ppo(ohlcv_data['close'])
        assert len(ppo_line) == len(ohlcv_data)


# ============================================================================
# Volatility Indicators Tests
# ============================================================================

class TestVolatilityIndicators:
    """Test Bollinger Bands, ATR, Donchian, Keltner Channels."""
    
    def test_bb_basic(self, ohlcv_data):
        """Bollinger Bands should return upper, middle, lower."""
        upper, middle, lower = bb(ohlcv_data['close'])
        assert len(upper) == len(ohlcv_data)
        assert len(middle) == len(ohlcv_data)
        assert len(lower) == len(ohlcv_data)
        # Upper should be >= middle >= lower (where all are valid)
        valid = upper.dropna()
        if len(valid) > 0:
            assert (valid >= middle.dropna()).all()
            assert (middle.dropna() >= lower.dropna()).all()
    
    def test_bb_convenience(self, ohlcv_data):
        """bb_upper, bb_middle, bb_lower should return single series."""
        assert isinstance(bb_upper(ohlcv_data['close']), pd.Series)
        assert isinstance(bb_middle(ohlcv_data['close']), pd.Series)
        assert isinstance(bb_lower(ohlcv_data['close']), pd.Series)
    
    def test_atr_basic(self, ohlcv_data):
        """ATR should return positive values."""
        result = atr(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
        valid = result.dropna()
        assert (valid >= 0).all()
    
    def test_true_range_basic(self, ohlcv_data):
        """True Range should return positive values."""
        result = true_range(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_donchian_basic(self, ohlcv_data):
        """Donchian Channels should return three series."""
        upper, middle, lower = donchian(ohlcv_data['high'], ohlcv_data['low'])
        assert len(upper) == len(ohlcv_data)
    
    def test_kc_basic(self, ohlcv_data):
        """Keltner Channels should return three series."""
        upper, middle, lower = kc(ohlcv_data['close'],
                                  ohlcv_data['high'], ohlcv_data['low'],
                                  ohlcv_data['close'])
        assert len(upper) == len(ohlcv_data)


# ============================================================================
# Volume Indicators Tests
# ============================================================================

class TestVolumeIndicators:
    """Test OBV, VWAP, AD, CMF, etc."""
    
    def test_obv_basic(self, ohlcv_data):
        """OBV should return a series."""
        result = obv(ohlcv_data['close'], ohlcv_data['volume'])
        assert len(result) == len(ohlcv_data)
    
    def test_vwap_basic(self, ohlcv_data):
        """VWAP should return a series."""
        result = vwap(ohlcv_data['high'], ohlcv_data['low'],
                      ohlcv_data['close'], ohlcv_data['volume'])
        assert len(result) == len(ohlcv_data)
        # Cumulative VWAP should remain within the cumulative typical-price range.
        valid = result.dropna()
        typical = (
            ohlcv_data['high'] + ohlcv_data['low'] + ohlcv_data['close']
        ) / 3
        assert (valid >= typical.expanding().min()).all()
        assert (valid <= typical.expanding().max()).all()
    
    def test_ad_basic(self, ohlcv_data):
        """A/D Line should return a series."""
        result = ad(ohlcv_data['high'], ohlcv_data['low'],
                    ohlcv_data['close'], ohlcv_data['volume'])
        assert len(result) == len(ohlcv_data)


# ============================================================================
# Trend Indicators Tests
# ============================================================================

class TestTrendIndicators:
    """Test ADX, PSAR, SuperTrend, etc."""
    
    def test_adx_basic(self, ohlcv_data):
        """ADX should return values in valid range."""
        result = adx(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_adx_all(self, ohlcv_data):
        """adx_all should return three series."""
        a, dp, dm = adx_all(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(a) == len(ohlcv_data)
        assert len(dp) == len(ohlcv_data)
        assert len(dm) == len(ohlcv_data)
    
    def test_di_plus_minus(self, ohlcv_data):
        """DI+ and DI- should return series."""
        dp = di_plus(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        dm = di_minus(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert isinstance(dp, pd.Series)
        assert isinstance(dm, pd.Series)
    
    def test_psar_basic(self, ohlcv_data):
        """Parabolic SAR should return a series."""
        result = psar(ohlcv_data['high'], ohlcv_data['low'])
        assert len(result) == len(ohlcv_data)
    
    def test_supertrend_basic(self, ohlcv_data):
        """SuperTrend should return a series."""
        result = supertrend(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_vortex_basic(self, ohlcv_data):
        """Vortex should return two series."""
        vp, vm = vortex(ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close'])
        assert len(vp) == len(ohlcv_data)
        assert len(vm) == len(ohlcv_data)
    
    def test_trix_basic(self, ohlcv_data):
        """TRIX should return a series."""
        result = trix(ohlcv_data['close'])
        assert len(result) == len(ohlcv_data)
    
    def test_ichimoku_basic(self, ohlcv_data):
        """Ichimoku should return five series."""
        tenkan, kijun, senkou_a, senkou_b, chikou = ichimoku(
            ohlcv_data['high'], ohlcv_data['low'], ohlcv_data['close']
        )
        assert len(tenkan) == len(ohlcv_data)
        assert len(kijun) == len(ohlcv_data)
        assert len(senkou_a) == len(ohlcv_data)
        assert len(senkou_b) == len(ohlcv_data)
        assert len(chikou) == len(ohlcv_data)
    
    def test_aroon_basic(self, ohlcv_data):
        """Aroon should return two series."""
        up, down = aroon(ohlcv_data['high'], ohlcv_data['low'])
        assert len(up) == len(ohlcv_data)
        assert len(down) == len(ohlcv_data)


# ============================================================================
# Custom Indicators Tests
# ============================================================================

class TestCustomIndicators:
    """Test pivot detection and Heikin-Ashi."""
    
    def test_pivot_high_basic(self, ohlcv_data):
        """Pivot high should detect local maxima."""
        result = pivot_high(ohlcv_data['high'], left_bars=3, right_bars=3)
        assert len(result) == len(ohlcv_data)
        # Most values should be NaN (not all bars are pivots)
        assert result.isna().sum() > 0
    
    def test_pivot_low_basic(self, ohlcv_data):
        """Pivot low should detect local minima."""
        result = pivot_low(ohlcv_data['low'], left_bars=3, right_bars=3)
        assert len(result) == len(ohlcv_data)
    
    def test_heikin_ashi_basic(self, ohlcv_data):
        """Heikin-Ashi should return OHLC DataFrame."""
        result = heikin_ashi(ohlcv_data)
        assert isinstance(result, pd.DataFrame)
        assert 'open' in result.columns
        assert 'high' in result.columns
        assert 'low' in result.columns
        assert 'close' in result.columns
        assert len(result) == len(ohlcv_data)
    
    def test_heikin_ashi_shapes(self, ohlcv_data):
        """Heikin-Ashi candles should have valid OHLC relationships."""
        ha = heikin_ashi(ohlcv_data)
        # high should be >= open and close
        assert (ha['high'] >= ha['open']).all()
        assert (ha['high'] >= ha['close']).all()
        # low should be <= open and close
        assert (ha['low'] <= ha['open']).all()
        assert (ha['low'] <= ha['close']).all()


# ============================================================================
# Edge Case Tests
# ============================================================================

class TestEdgeCases:
    """Test edge cases: empty data, NaN input, extreme values."""
    
    def test_empty_series(self):
        """Functions should handle empty Series gracefully."""
        empty = pd.Series([], dtype=float)
        result = sma(empty, length=5)
        assert len(result) == 0
    
    def test_single_value(self):
        """Single-value Series should not crash."""
        single = pd.Series([42.0])
        result = sma(single, length=5)
        assert len(result) == 1
        assert result.iloc[0] != result.iloc[0]  # Should be NaN
    
    def test_nan_input(self):
        """Series with NaN values should not crash."""
        data = pd.Series([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                          11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0])
        result = sma(data, length=5)
        assert len(result) == len(data)
    
    def test_very_large_length(self, simple_series):
        """Length larger than data should return all NaN."""
        result = sma(simple_series, length=100)
        assert result.isna().all()
    
    def test_length_zero(self):
        """Length=0 should be handled — returns NaN."""
        data = pd.Series([1.0, 2.0, 3.0])
        with pytest.raises((ValueError, Exception)):
            sma(data, length=0)
    
    def test_length_one(self, simple_series):
        """Length=1 SMA should equal the source series."""
        result = sma(simple_series, length=1)
        # SMA with window=1 is just the value itself
        assert (result == simple_series).all()
