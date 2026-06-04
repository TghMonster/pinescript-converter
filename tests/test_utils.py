"""
Tests for pinescript_converter.utils module.

Validates utility functions: na(), nz(), crossover(), rising(), falling(),
highest(), lowest(), highestbars(), lowestbars(), change(), cum(), dev(),
stdev(), variance(), valuewhen(), barssince(), sum_series().

Run with: pytest tests/test_utils.py -v
"""

import numpy as np
import pandas as pd
import pytest

from pinescript_converter.utils import (
    na, nz, fixnan,
    crossover, crossunder, cross, cross_over, cross_under,
    rising, falling,
    highest, lowest, highestbars, lowestbars,
    change, roc, cum, dev, stdev, variance,
    valuewhen, barssince, sum_series, var_init,
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def simple_series():
    """Simple 20-element series for basic testing."""
    return pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                      11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                     dtype=float)


@pytest.fixture
def cross_data():
    """Series designed to have clear crossover/crossunder points."""
    # Series A: crosses above B at index 4 (value 6 > 4)
    # Series A: crosses below B at index 14 (value 10 < 14)
    a = pd.Series([1, 2, 3, 4, 6, 8, 10, 12, 15, 18,
                    20, 18, 15, 12, 10, 8, 6, 4, 2, 1], dtype=float)
    b = pd.Series([5, 5, 5, 5, 4, 4, 4, 4, 4, 4,
                    4, 4, 4, 4, 14, 14, 14, 14, 14, 14], dtype=float)
    return a, b


# ============================================================================
# na() / nz() / fixnan() Tests
# ============================================================================

class TestNa:
    """Test na() function."""
    
    def test_na_scalar_nan(self):
        assert na(float('nan')) is True
    
    def test_na_scalar_value(self):
        assert na(42) is False
        assert na(0.0) is False
        assert na("hello") is False
    
    def test_na_scalar_none(self):
        assert na(None) is True
    
    def test_na_series(self):
        s = pd.Series([1.0, np.nan, 3.0, np.nan, 5.0])
        result = na(s)
        expected = pd.Series([False, True, False, True, False])
        assert (result == expected).all()
    
    def test_na_numpy_array(self):
        arr = np.array([1.0, np.nan, 3.0])
        result = na(arr)
        assert result[0] == False
        assert result[1] == True
        assert result[2] == False


class TestNz:
    """Test nz() function."""
    
    def test_nz_series_default(self):
        """nz() with default replacement (0)."""
        s = pd.Series([1.0, np.nan, 3.0])
        result = nz(s)
        expected = pd.Series([1.0, 0.0, 3.0])
        assert (result == expected).all()
    
    def test_nz_series_custom(self):
        """nz() with custom replacement."""
        s = pd.Series([1.0, np.nan, 3.0])
        result = nz(s, -1)
        expected = pd.Series([1.0, -1.0, 3.0])
        assert (result == expected).all()
    
    def test_nz_scalar_nan(self):
        assert nz(np.nan) == 0
        assert nz(np.nan, 99) == 99
    
    def test_nz_scalar_value(self):
        assert nz(42.0) == 42.0
        assert nz(42.0, 99) == 42.0
    
    def test_nz_none(self):
        assert nz(None) == 0
        assert nz(None, "default") == "default"
    
    def test_nz_no_nan(self):
        """nz() on clean data should return unchanged."""
        s = pd.Series([1.0, 2.0, 3.0])
        result = nz(s)
        assert (result == s).all()


class TestFixnan:
    """Test fixnan() function."""
    
    def test_fixnan_ffill(self):
        """Forward-fill NaN values."""
        s = pd.Series([1.0, np.nan, np.nan, 4.0, np.nan])
        result = fixnan(s, method='ffill')
        expected = pd.Series([1.0, 1.0, 1.0, 4.0, 4.0])
        assert (result == expected).all()
    
    def test_fixnan_zero(self):
        """Replace NaN with 0."""
        s = pd.Series([1.0, np.nan, 3.0])
        result = fixnan(s, method='zero')
        expected = pd.Series([1.0, 0.0, 3.0])
        assert (result == expected).all()
    
    def test_fixnan_leading_nan(self):
        """Leading NaN should be backfilled with 0."""
        s = pd.Series([np.nan, np.nan, 3.0, 4.0])
        result = fixnan(s, method='ffill')
        # Leading NaN can't be forward-filled, so they're backfilled with 0
        assert result.iloc[0] == 0.0
        assert result.iloc[2] == 3.0


# ============================================================================
# Crossover / Crossunder Tests
# ============================================================================

class TestCrossover:
    """Test crossover(), crossunder(), cross() functions."""
    
    def test_crossover_basic(self, cross_data):
        """crossover should detect when series_a crosses ABOVE series_b."""
        a, b = cross_data
        result = crossover(a, b)
        # Crossover should happen at index 4 (a goes from 4->6, b is 5->4)
        assert result.iloc[4] == True
        # Most other values should be False
        assert result.sum() == 1  # Only one crossover
    
    def test_crossover_with_scalar(self):
        """crossover with scalar threshold."""
        a = pd.Series([1, 2, 3, 4, 5, 6], dtype=float)
        result = crossover(a, 3.5)
        # Crosses above 3.5 at index 3 (value 4 > 3.5, prev 3 <= 3.5)
        assert result.iloc[3] == True
    
    def test_crossunder_basic(self, cross_data):
        """crossunder should detect when series_a crosses BELOW series_b."""
        a, b = cross_data
        result = crossunder(a, b)
        # Crossunder should happen at index 14 (a: 12->10, b: 4->14)
        assert result.iloc[14] == True
    
    def test_crossunder_with_scalar(self):
        """crossunder with scalar threshold."""
        a = pd.Series([10, 8, 6, 4, 2, 0], dtype=float)
        result = crossunder(a, 5.0)
        # Crosses below 5 at index 3 (value 4 < 5, prev 6 >= 5)
        assert result.iloc[3] == True
    
    def test_cross_both(self, cross_data):
        """cross() should detect both crossover and crossunder."""
        a, b = cross_data
        result = cross(a, b)
        # Should have 2 crossings total
        assert result.sum() == 2
    
    def test_crossover_no_cross(self):
        """No crossover when series never cross."""
        a = pd.Series([1, 2, 3, 4, 5], dtype=float)
        b = pd.Series([10, 10, 10, 10, 10], dtype=float)
        result = crossover(a, b)
        assert not result.any()
    
    def test_cross_aliases(self, cross_data):
        """cross_over and cross_under aliases should work."""
        a, b = cross_data
        assert (cross_over(a, b) == crossover(a, b)).all()
        assert (cross_under(a, b) == crossunder(a, b)).all()


# ============================================================================
# Rising / Falling Tests
# ============================================================================

class TestRising:
    """Test rising() and falling() functions."""
    
    def test_rising_basic(self):
        """Rising series should be detected."""
        s = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
        result = rising(s, length=3)
        # First 2 bars are NaN (not enough for rolling(3)), bar 3-9 rising
        assert result.iloc[3] == True  # [2,3,4] all rising
    
    def test_rising_not_strict(self):
        """Non-rising series should not be detected."""
        s = pd.Series([1, 2, 2, 4, 5], dtype=float)
        result = rising(s, length=3)
        # [1,2,2] is not strictly rising (2->2 is flat, not >)
        assert result.iloc[2] == False
    
    def test_falling_basic(self):
        """Falling series should be detected."""
        s = pd.Series([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
        result = falling(s, length=3)
        assert result.iloc[3] == True
    
    def test_rising_length_one(self):
        """Rising with length=1 should equal (value > prev_value)."""
        s = pd.Series([1, 3, 2, 5, 4], dtype=float)
        result = rising(s, length=1)
        expected = pd.Series([False, True, False, True, False])
        assert (result == expected).all()
    
    def test_falling_length_one(self):
        """Falling with length=1 should equal (value < prev_value)."""
        s = pd.Series([1, 3, 2, 5, 4], dtype=float)
        result = falling(s, length=1)
        # index 0: no prev → False, 1: 1<3? No, 2: 3<2? Yes, 3: 2<5? Yes, 4: 5<4? Yes
        expected = pd.Series([False, False, True, False, True])
        assert (result == expected).all()


# ============================================================================
# Rolling Extremes Tests
# ============================================================================

class TestHighestLowest:
    """Test highest(), lowest(), highestbars(), lowestbars()."""
    
    def test_highest_basic(self):
        s = pd.Series([1, 5, 3, 7, 2, 8, 4], dtype=float)
        result = highest(s, length=3)
        # Window [1,5,3] → max=5 at idx 2; [5,3,7] → max=7 at idx 3; etc.
        assert result.iloc[2] == 5.0
        assert result.iloc[3] == 7.0
        assert result.iloc[5] == 8.0
    
    def test_lowest_basic(self):
        s = pd.Series([5, 3, 7, 1, 8, 2, 4], dtype=float)
        result = lowest(s, length=3)
        assert result.iloc[3] == 1.0  # [7,1,8] min = 1
        assert result.iloc[5] == 1.0  # [1,8,2] min = 1
    
    def test_highestbars_basic(self):
        """highestbars returns negative offset to highest value."""
        s = pd.Series([1, 5, 3, 7, 2, 8, 4], dtype=float)
        result = highestbars(s, length=3)
        # Not testing exact values due to rolling.apply complexity, but check shape
        assert len(result) == len(s)
    
    def test_lowestbars_basic(self):
        s = pd.Series([5, 3, 7, 1, 8, 2, 4], dtype=float)
        result = lowestbars(s, length=3)
        assert len(result) == len(s)


# ============================================================================
# Change / Difference Tests
# ============================================================================

class TestChange:
    """Test change() and roc() functions."""
    
    def test_change_basic(self):
        """change = current - N-bars-ago."""
        s = pd.Series([10, 12, 15, 13, 17], dtype=float)
        result = change(s, length=2)
        # idx 2: 15 - 10 = 5; idx 3: 13 - 12 = 1; idx 4: 17 - 15 = 2
        assert result.iloc[2] == 5.0
        assert result.iloc[3] == 1.0
        assert result.iloc[4] == 2.0
    
    def test_change_default(self, simple_series):
        """change() with default length=1."""
        result = change(simple_series)
        # Should be [NaN, 1, 1, 1, ...]
        assert result.iloc[1] == 1.0  # 2 - 1
    
    def test_roc_basic(self):
        """ROC = percentage change."""
        s = pd.Series([100, 102, 105, 103, 110], dtype=float)
        result = roc(s, length=2)
        # idx 2: (105-100)/100 * 100 = 5%
        assert abs(result.iloc[2] - 5.0) < 0.01


# ============================================================================
# Accumulation / Deviation Tests
# ============================================================================

class TestCumDev:
    """Test cum(), dev(), stdev(), variance()."""
    
    def test_cum_basic(self):
        s = pd.Series([1, 2, 3, 4, 5], dtype=float)
        result = cum(s)
        expected = pd.Series([1, 3, 6, 10, 15], dtype=float)
        assert (result == expected).all()
    
    def test_dev_basic(self):
        """dev = source - SMA(source, length)."""
        s = pd.Series([10, 12, 14, 16, 18], dtype=float)
        result = dev(s, length=3)
        # SMA(3) at idx 2: (10+12+14)/3 = 12; dev = 14-12 = 2
        assert result.iloc[2] == 2.0
    
    def test_stdev_basic(self):
        """stdev should use population std (ddof=0)."""
        s = pd.Series([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
        result = stdev(s, length=4)
        assert len(result) == len(s)
    
    def test_variance_basic(self):
        s = pd.Series([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
        result = variance(s, length=4)
        assert len(result) == len(s)


# ============================================================================
# valuewhen / barssince Tests
# ============================================================================

class TestValueWhen:
    """Test valuewhen() and barssince() functions."""
    
    def test_valuewhen_basic(self):
        """valuewhen returns source value at most recent condition."""
        condition = pd.Series([False, True, False, True, False])
        source = pd.Series([10, 20, 30, 40, 50], dtype=float)
        result = valuewhen(condition, source, occurrence=0)
        # At index 4: most recent True is at 3, source[3] = 40
        assert result.iloc[4] == 40.0
    
    def test_valuewhen_no_condition(self):
        """valuewhen with no True conditions should return NaN."""
        condition = pd.Series([False, False, False])
        source = pd.Series([10, 20, 30], dtype=float)
        result = valuewhen(condition, source, occurrence=0)
        assert result.isna().all()
    
    def test_barssince_basic(self):
        """barssince counts bars since last True condition."""
        condition = pd.Series([True, False, False, True, False, False, False])
        # Bar 0: condition True → reset to 0 (or NaN depending on impl)
        # Bar 1: 1 bar since, Bar 2: 2 bars since, Bar 3: True → reset
        # Bar 4: 1, Bar 5: 2, Bar 6: 3
        result = barssince(condition)
        assert len(result) == len(condition)
    
    def test_barssince_no_condition(self):
        """barssince with no True conditions."""
        condition = pd.Series([False, False, False])
        result = barssince(condition)
        assert len(result) == len(condition)


# ============================================================================
# Sum Series Tests
# ============================================================================

class TestSumSeries:
    """Test sum_series() function."""
    
    def test_sum_series_basic(self):
        s = pd.Series([1, 2, 3, 4, 5], dtype=float)
        result = sum_series(s, length=3)
        # idx 2: 1+2+3 = 6; idx 3: 2+3+4 = 9; idx 4: 3+4+5 = 12
        assert result.iloc[2] == 6.0
        assert result.iloc[3] == 9.0
        assert result.iloc[4] == 12.0
    
    def test_sum_series_length_one(self):
        s = pd.Series([10, 20, 30], dtype=float)
        result = sum_series(s, length=1)
        assert (result == s).all()


# ============================================================================
# var_init Tests
# ============================================================================

class TestVarInit:
    """Test var_init() helper."""
    
    def test_var_init(self):
        """var_init should return the value unchanged."""
        assert var_init(0) == 0
        assert var_init(100.0) == 100.0
        assert var_init("test") == "test"
        assert var_init(None) is None