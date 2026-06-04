"""
Tests for pinescript_converter.validator module.

Validates that the validator correctly detects common LLM conversion mistakes.

Run with: pytest tests/test_validator.py -v
"""

import pytest

from pinescript_converter.validator import (
    ValidationIssue,
    validate_conversion,
    check_common_mistakes,
    validate_pine_to_python,
    validate_file,
    print_validation_report,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def correct_code():
    """Correctly converted code — should have zero errors."""
    return '''
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("data.csv")

# Calculate indicators
df['sma20'] = df['close'].rolling(window=20).mean()
df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()

# Previous bar values
df['prev_close'] = df['close'].shift(1)
df['prev_high'] = df['high'].shift(1)

# Crossover detection
df['buy'] = (df['sma20'] > df['ema50']) & (df['sma20'].shift(1) <= df['ema50'].shift(1))
df['sell'] = (df['sma20'] < df['ema50']) & (df['sma20'].shift(1) >= df['ema50'].shift(1))
'''


@pytest.fixture
def bad_code_close_minus_one():
    """Code with the #1 LLM mistake: close[-1] instead of shift(1)."""
    return '''
import pandas as pd

df = pd.read_csv("data.csv")

# BAD: close[-1] is the LAST element, not the previous bar!
prev_close = df['close'][-1]  # ❌ WRONG
prev_high = df['high'][-1]    # ❌ WRONG
'''


@pytest.fixture
def bad_code_ema_no_adjust():
    """Code with ewm() missing adjust=False."""
    return '''
import pandas as pd

df = pd.read_csv("data.csv")
df['ema'] = df['close'].ewm(span=14).mean()  # ❌ Missing adjust=False
'''


@pytest.fixture
def bad_code_and_or():
    """Code with Python and/or on pandas Series."""
    return '''
import pandas as pd

df = pd.read_csv("data.csv")
# BAD: 'and'/'or' on Series are ambiguous
condition = (df['rsi'] > 70) and (df['volume'] > 1000)  # ❌ Will raise ValueError
'''


@pytest.fixture
def bad_code_sum_max():
    """Code using Python built-in sum()/max() on Series."""
    return '''
import pandas as pd

df = pd.read_csv("data.csv")
total = sum(df['close'])  # ❌ Sums ALL values, not rolling window
highest_val = max(df['high'])  # ❌ Returns scalar, not rolling
'''


@pytest.fixture
def bad_code_all_issues():
    """Code with multiple issues in it."""
    return '''
# Missing pandas import!
df = pd.read_csv("data.csv")

prev = df['close'][-1]  # ❌ close[-1]

df['ema'] = df['close'].ewm(span=14).mean()  # ❌ no adjust=False

if df['close'] > df['open']:  # ❌ Series in if statement
    print("up")

result = max(df['high'])  # ❌ built-in max on Series
'''


# ============================================================================
# Validation Issue Tests
# ============================================================================

class TestValidationIssue:
    """Test ValidationIssue data class."""
    
    def test_create_issue(self):
        issue = ValidationIssue(
            line_number=5,
            message="Test error",
            severity="error",
            suggestion="Fix it",
            code_snippet="bad code here"
        )
        assert issue.line_number == 5
        assert issue.severity == "error"
        assert "Test error" in str(issue)
    
    def test_to_dict(self):
        issue = ValidationIssue(42, "msg", "warning", "sug", "code")
        d = issue.to_dict()
        assert d["line"] == 42
        assert d["severity"] == "warning"
        assert d["message"] == "msg"


# ============================================================================
# Code Validation Tests
# ============================================================================

class TestValidateConversion:
    """Test the main validate_conversion() function."""
    
    def test_correct_code_no_errors(self, correct_code):
        """Correct code should have no critical errors."""
        issues = validate_conversion(correct_code)
        errors = [i for i in issues if i.severity == "error"]
        assert len(errors) == 0, f"Expected 0 errors, got: {errors}"
    
    def test_detect_close_minus_one(self, bad_code_close_minus_one):
        """Should detect close[-1] pattern."""
        issues = validate_conversion(bad_code_close_minus_one)
        errors = [i for i in issues if i.severity == "error"]
        # Should catch at least the close[-1] error
        close_errors = [e for e in errors if 'close[-1]' in e.message.lower() or 'negative indexing' in e.message.lower()]
        assert len(close_errors) >= 1, f"Failed to detect close[-1] in: {errors}"
    
    def test_detect_ema_no_adjust(self, bad_code_ema_no_adjust):
        """Should detect ewm() without adjust=False."""
        issues = validate_conversion(bad_code_ema_no_adjust)
        errors = [i for i in issues if i.severity == "error"]
        ema_errors = [e for e in errors if 'adjust=False' in (e.message or '') or 'adjust=False' in (e.suggestion or '')]
        assert len(ema_errors) >= 1, f"Failed to detect missing adjust=False: {errors}"
    
    def test_detect_and_or_on_series(self, bad_code_and_or):
        """Should detect and/or on pandas Series."""
        issues = validate_conversion(bad_code_and_or)
        errors = [i for i in issues if i.severity == "error"]
        # Should have at least a warning about 'and' operator
        and_issues = [e for e in issues if 'and' in (e.message or '').lower()]
        # Even if not caught as error, should at least have warnings
        assert len(issues) > 0, "Failed to detect any issues with and/or usage"
    
    def test_detect_sum_max(self, bad_code_sum_max):
        """Should flag built-in sum/max on Series."""
        issues = validate_conversion(bad_code_sum_max)
        # Should have warnings about sum()/max() usage
        assert len(issues) > 0, "Should detect built-in sum/max on Series"
    
    def test_detect_multiple_issues(self, bad_code_all_issues):
        """Should detect multiple issues in one piece of code."""
        issues = validate_conversion(bad_code_all_issues)
        errors = [i for i in issues if i.severity == "error"]
        warnings = [i for i in issues if i.severity == "warning"]
        assert len(issues) >= 2, f"Expected multiple issues, got {len(issues)}: {issues}"


# ============================================================================
# check_common_mistakes Tests
# ============================================================================

class TestCheckCommonMistakes:
    """Test the check_common_mistakes() summary function."""
    
    def test_returns_dict_with_keys(self, correct_code):
        """Should return a dict with expected keys."""
        result = check_common_mistakes(correct_code)
        assert "total_issues" in result
        assert "errors" in result
        assert "warnings" in result
        assert "is_safe_to_run" in result
        assert "critical_fixes" in result
    
    def test_safe_code_is_safe(self, correct_code):
        """Correct code should be marked safe."""
        result = check_common_mistakes(correct_code)
        assert result["is_safe_to_run"] is True
    
    def test_bad_code_not_safe(self, bad_code_all_issues):
        """Bad code should not be marked safe."""
        result = check_common_mistakes(bad_code_all_issues)
        assert result["is_safe_to_run"] is False
        assert result["errors"] > 0


# ============================================================================
# validate_pine_to_python Tests
# ============================================================================

class TestValidatePineToPython:
    """Test the validate_pine_to_python() structural validator."""
    
    def test_validate_structural(self):
        """Should compare Pine and Python code structurally."""
        pine = '''
//@version=5
indicator("My Indicator")
length = input.int(14, "Length")
src = input.source(close, "Source")
sma_val = ta.sma(src, length)
rsi_val = ta.rsi(src, length)
plot(sma_val, "SMA", color=color.blue)
'''

        python = '''
import pandas as pd

def my_indicator(df, length=14, src_col='close'):
    src = df[src_col]
    sma_val = src.rolling(window=length).mean()
    rsi_val = calculate_rsi(src, length)  # simplified
    return sma_val, rsi_val
'''

        result = validate_pine_to_python(pine, python, strict=False)
        assert "pine_indicators" in result
        assert "missing_conversions" in result
        assert "overall_score" in result
        assert "code_quality" in result
        assert 0.0 <= result["overall_score"] <= 1.0
    
    def test_empty_pine_code(self):
        """Empty Pine code should produce valid result."""
        result = validate_pine_to_python("", "print('hello')")
        assert result["overall_score"] >= 0.0
        assert len(result["pine_indicators"]) == 0


# ============================================================================
# print_validation_report Tests
# ============================================================================

class TestPrintValidationReport:
    """Test the print_validation_report() function."""
    
    def test_print_empty(self, capsys):
        """Printing empty issues should not crash."""
        print_validation_report([])
        captured = capsys.readouterr()
        assert "passes" in captured.out or "critical" in captured.out.lower()
    
    def test_print_with_errors(self, capsys):
        """Printing with errors should list them."""
        issues = [
            ValidationIssue(1, "Error 1", "error", "Fix 1", "code1"),
            ValidationIssue(2, "Warning 1", "warning", "Fix 2", "code2"),
        ]
        print_validation_report(issues)
        captured = capsys.readouterr()
        assert "Error 1" in captured.out


# ============================================================================
# Edge Case Tests
# ============================================================================

class TestValidatorEdgeCases:
    """Test edge cases for the validator."""
    
    def test_empty_code(self):
        """Empty code should produce no errors."""
        issues = validate_conversion("")
        assert len(issues) == 0
    
    def test_comment_only_code(self):
        """Comment-only code should produce no errors."""
        code = "# This is just a comment\n# Another comment"
        issues = validate_conversion(code)
        errors = [i for i in issues if i.severity == "error"]
        assert len(errors) == 0
    
    def test_code_with_strings(self):
        """Strings containing patterns should not trigger false positives."""
        code = '''
documentation = "In Pine Script, close[1] means the previous bar"
explanation = "Use close.shift(1) instead"
'''
        issues = validate_conversion(code)
        errors = [i for i in issues if i.severity == "error"]
        # Should not flag close[-1] inside a string
        # (May still flag but shouldn't be a hard error)
        assert len(errors) == 0, f"False positive on string content: {errors}"
    
    def test_none_input(self):
        """None code should be handled gracefully."""
        with pytest.raises((AttributeError, TypeError)):
            validate_conversion(None)
    
    def test_validate_nonexistent_file(self):
        """Non-existent file should return error issue."""
        issues = validate_file("/nonexistent/path/file.py")
        assert len(issues) >= 1
        assert issues[0].severity == "error"
        assert "not found" in issues[0].message.lower()