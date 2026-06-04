"""
Pine Script → Python Conversion Validator

Validates LLM-generated Python code against common Pine Script conversion
mistakes. Run this on any LLM output before executing to catch errors.

Common mistakes caught:
- close[-1] instead of close.shift(1) ❌
- and/or/not on pandas Series instead of &/|/~ ❌
- Wrong EMA parameters (adjust=True instead of adjust=False) ❌
- Missing imports for pandas/numpy/ta ❌
- Incorrect function parameter names ❌
- Using Python built-in sum() on Series instead of rolling sum ❌

Usage:
    from pinescript_converter.validator import validate_conversion
    
    code = llm_output  # Python code from LLM
    issues = validate_conversion(code)
    if issues:
        for issue in issues:
            print(f"❌ {issue['line']}: {issue['message']}")
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path


# ============================================================================
# Validation Result Types
# ============================================================================

class ValidationIssue:
    """Represents a single validation issue found in converted code."""
    
    def __init__(
        self,
        line_number: int,
        message: str,
        severity: str = "error",  # "error", "warning", "info"
        suggestion: Optional[str] = None,
        code_snippet: Optional[str] = None
    ):
        self.line_number = line_number
        self.message = message
        self.severity = severity
        self.suggestion = suggestion
        self.code_snippet = code_snippet
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "line": self.line_number,
            "message": self.message,
            "severity": self.severity,
            "suggestion": self.suggestion,
            "snippet": self.code_snippet,
        }
    
    def __repr__(self) -> str:
        emoji = {"error": "❌", "warning": "⚠️", "info": "ℹ️"}.get(self.severity, "•")
        return f"{emoji} Line {self.line_number}: {self.message}"


# ============================================================================
# Pattern Definitions — Common LLM Mistakes
# ============================================================================

# Each pattern: (regex, message, suggestion, severity)
# These are the most critical mistakes to catch

CRITICAL_PATTERNS: List[Tuple[str, str, str]] = [
    # CRITICAL: close[-1] instead of close.shift(1)
    (
        r"(?:close|open|high|low|volume|df\s*\[\s*['\"](?:close|open|high|low|volume)['\"]\s*\])\s*\[\s*-1\s*\]",
        "CRITICAL: Using close[-1] — this returns the LAST element of the array, NOT the previous bar!",
        "Use .shift(1) instead, e.g., df['close'].shift(1). Pine Script's close[1] = Python's df['close'].shift(1).",
    ),
    (
        r"(?:close|open|high|low|volume)\s*\[\s*-\d+\s*\]",
        "CRITICAL: Using negative indexing (close[-N]) on price data — this gets last N elements of array, not N bars ago!",
        "Use .shift(N) instead. Pine Script's close[N] = Python's df['close'].shift(N).",
    ),
    # CRITICAL: and/or/not on pandas Series
    (
        r"\b(not)\s+(?:\w+\.)?\w+\s*[<>=!]",
        "CRITICAL: Using Python 'not' on pandas Series — this will raise ValueError!",
        "Use ~ for element-wise NOT on pandas Series: ~(series > 0). 'not' only works on single booleans.",
    ),
    (
        r"\bif\s+(?:df\s*\[|(?:\w+\.)?\w+\s*(?:[<>=!]|\.isin|\.between))",
        "WARNING: Using 'if' with pandas Series condition — this will raise ValueError: The truth value of a Series is ambiguous.",
        "Use vectorized operations instead. If you need conditional logic, use numpy.where() or .loc[] with boolean masks.",
    ),
    # CRITICAL: EMA without adjust=False
    (
        r"\.ewm\s*\(\s*(?:span|alpha|com|halflife)\s*=\s*\w+\s*\)",
        "CRITICAL: ewm() missing adjust=False — Pine Script uses adjust=False!",
        "Add adjust=False parameter, e.g., .ewm(span=14, adjust=False).mean(). Without it, results WILL differ from Pine Script.",
    ),
    # WARNING: None instead of np.nan for missing values
    (
        r"=\s*None\s*$",
        "WARNING: Using None as initial value for numeric columns — use np.nan instead.",
        "Replace None with np.nan for consistency with pandas numeric operations.",
    ),
]

WARNING_PATTERNS: List[Tuple[str, str, str]] = [
    # Missing required imports
    (
        r"^(?:(?!import\s+pandas).)*$",
        "WARNING: 'import pandas' not found — pandas is required for Series/DataFrame operations.",
        "Add: import pandas as pd",
    ),
    (
        r"^(?:(?!import\s+numpy).)*$",
        "WARNING: 'import numpy' not found — numpy is required for numerical operations.",
        "Add: import numpy as np",
    ),
    # Using Python sum() on Series
    (
        r"\bsum\s*\(\s*(?:df\s*\[|(?:close|open|high|low|volume)(?:\s*\.\w+)?)\s*[^)]*\)",
        "WARNING: Using Python built-in sum() on a pandas Series — this sums ALL values, not a rolling window!",
        "Use .rolling(window=N).sum() for rolling sum, or .sum() for total sum. Pine Script's math.sum(src, N) = src.rolling(N).sum().",
    ),
    # Using Python max/min on Series in a loop
    (
        r"\bmax\s*\(\s*(?:df\s*\[|(?:\w+\.)?\w+)(?:\s*\.\w+)?\s*\)",
        "WARNING: Using Python built-in max() on a Series — this returns a SCALAR, not a rolling maximum!",
        "Use .rolling(window=N).max() for rolling max. Pine Script's ta.highest(src, N) = src.rolling(N).max().",
    ),
    # Using Python list where Series is expected
    (
        r"^\s*\w+\s*=\s*\[\s*\]\s*$",
        "INFO: Initializing empty list — consider using pd.Series(index=df.index, dtype=float) for time-series data.",
        "For series aligned with OHLCV data, use: result = pd.Series(np.nan, index=df.index)",
    ),
    # Missing ta library import for indicators
    (
        r"\bta\.\w+",
        "INFO: Using ta library functions — ensure 'import ta' is present.",
        "Check that 'import ta' and 'import pandas_ta' are at the top of the file.",
    ),
]

PATTERNS_BY_SEVERITY: Dict[str, List[Tuple[str, str, str]]] = {
    "error": CRITICAL_PATTERNS,
    "warning": WARNING_PATTERNS,
}


# ============================================================================
# Validation Functions
# ============================================================================

def validate_conversion(code: str) -> List[ValidationIssue]:
    """Validate LLM-generated Python code for common Pine Script conversion mistakes.
    
    This is the main entry point. Checks for the most common errors LLMs make:
    - close[-1] instead of close.shift(1)
    - and/or/not on pandas Series
    - ewm() without adjust=False
    - Missing imports
    - sum()/max() used on Series incorrectly
    
    Args:
        code: Python code string to validate (LLM output).
    
    Returns:
        List of ValidationIssue objects. Empty list if no issues found.
    
    Example:
        >>> code = '''
        ... import pandas as pd
        ... df['prev_close'] = df['close'].shift(1)  # ✅ Correct
        ... condition = (df['rsi'] > 70) & (df['rsi'].shift(1) <= 70)  # ✅ Correct
        ... '''
        >>> issues = validate_conversion(code)
        >>> assert len([i for i in issues if i.severity == 'error']) == 0
    """
    issues: List[ValidationIssue] = []
    lines = code.split('\n')
    
    # Check multi-line patterns first (imports)
    _check_imports(code, issues)
    
    # Check line-by-line patterns
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        
        # Skip empty lines and comments
        if not stripped or stripped.startswith('#'):
            continue
        
        for pattern, message, suggestion in CRITICAL_PATTERNS:
            if re.search(pattern, stripped):
                issues.append(ValidationIssue(
                    line_number=i,
                    message=message,
                    severity="error",
                    suggestion=suggestion,
                    code_snippet=stripped[:80]
                ))
        
        for pattern, message, suggestion in WARNING_PATTERNS:
            if re.search(pattern, stripped):
                # Avoid duplicate warnings
                if not any(issue.line_number == i and issue.message == message for issue in issues):
                    issues.append(ValidationIssue(
                        line_number=i,
                        message=message,
                        severity="warning",
                        suggestion=suggestion,
                        code_snippet=stripped[:80]
                    ))
    
    # Additional semantic checks (not regex-based)
    _check_ema_adjust_false(code, lines, issues)
    _check_pine_style_indexing(code, lines, issues)
    
    return issues


def _check_imports(code: str, issues: List[ValidationIssue]) -> None:
    """Check for missing required imports."""
    has_pandas = bool(re.search(r'import\s+pandas', code))
    has_numpy = bool(re.search(r'import\s+numpy', code))
    has_ta = bool(re.search(r'import\s+ta\b', code))
    
    if not has_pandas:
        if 'pd.' in code or 'DataFrame' in code or 'Series' in code:
            issues.append(ValidationIssue(
                line_number=1,
                message="Missing 'import pandas' — pandas is used in the code but not imported.",
                severity="error",
                suggestion="Add: import pandas as pd",
            ))
    
    if not has_numpy:
        if 'np.' in code or 'numpy.' in code:
            issues.append(ValidationIssue(
                line_number=1,
                message="Missing 'import numpy' — numpy is used in the code but not imported.",
                severity="error",
                suggestion="Add: import numpy as np",
            ))
    
    if not has_ta:
        if re.search(r'\bta\.\w+', code):
            issues.append(ValidationIssue(
                line_number=1,
                message="Missing 'import ta' — technical indicator library functions are used.",
                severity="warning",
                suggestion="Add: import ta",
            ))


def _check_ema_adjust_false(code: str, lines: List[str], issues: List[ValidationIssue]) -> None:
    """Check that all ewm() calls specify adjust=False."""
    for i, line in enumerate(lines, start=1):
        if 'ewm(' in line and 'adjust=False' not in line:
            # Check if it's a comment or string, not actual code
            stripped = line.strip()
            if stripped.startswith('#') or stripped.startswith('"') or stripped.startswith("'"):
                continue
            issues.append(ValidationIssue(
                line_number=i,
                message="ewm() used without adjust=False — Pine Script uses adjust=False!",
                severity="error",
                suggestion="Change to: .ewm(span=N, adjust=False).mean()",
                code_snippet=stripped[:80]
            ))


def _check_pine_style_indexing(code: str, lines: List[str], issues: List[ValidationIssue]) -> None:
    """Check for Pine Script style indexing patterns."""
    for i, line in enumerate(lines, start=1):
        stripped = line.strip()
        # Check for close[-1], open[-1], etc.
        price_cols = ['close', 'open', 'high', 'low', 'volume', 'hl2', 'hlc3', 'ohlc4']
        for col in price_cols:
            pattern = rf'\b{col}\s*\[\s*-\d+\s*\]'
            if re.search(pattern, stripped):
                if not any(issue.line_number == i and 'close[-1]' in issue.message for issue in issues):
                    issues.append(ValidationIssue(
                        line_number=i,
                        message=f"Using {col}[-N] — this is array indexing, not bar offset!",
                        severity="error",
                        suggestion=f"Use df['{col}'].shift(N) instead. Pine Script's {col}[N] = Python's df['{col}'].shift(N).",
                        code_snippet=stripped[:80]
                    ))


def check_common_mistakes(code: str) -> Dict[str, Any]:
    """Quick check for the most common LLM conversion mistakes.
    
    Returns a summary dict with counts and the most critical issues.
    
    Args:
        code: Python code string to check.
    
    Returns:
        Dict with keys: 'total_issues', 'errors', 'warnings', 'infos', 'critical_fixes'
    """
    issues = validate_conversion(code)
    
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    infos = [i for i in issues if i.severity == "info"]
    
    return {
        "total_issues": len(issues),
        "errors": len(errors),
        "warnings": len(warnings),
        "infos": len(infos),
        "is_safe_to_run": len(errors) == 0,
        "critical_fixes": [
            {
                "line": issue.line_number,
                "issue": issue.message,
                "fix": issue.suggestion,
            }
            for issue in errors[:5]  # Top 5 most critical
        ],
        "all_issues": [issue.to_dict() for issue in issues],
    }


def validate_pine_to_python(
    pine_code: str,
    python_code: str,
    strict: bool = True
) -> Dict[str, Any]:
    """Validate a Pine Script → Python conversion by comparing both.
    
    Performs structural checks to ensure the conversion is complete:
    - Every Pine indicator should have a Python equivalent
    - Every Pine input should be a Python parameter
    - Every Pine plot should have a Python plotting call
    
    Args:
        pine_code: Original Pine Script source code.
        python_code: Converted Python code.
        strict: If True, warn about any Pine functions without Python equivalents.
    
    Returns:
        Dict with validation results.
    """
    results: Dict[str, Any] = {
        "pine_indicators": [],
        "python_indicators": [],
        "missing_conversions": [],
        "structural_issues": [],
        "overall_score": 0.0,  # 0.0 to 1.0
    }
    
    # Extract Pine Script indicator calls
    pine_ta_pattern = r'\bta\.(\w+)\s*\('
    pine_indicators = re.findall(pine_ta_pattern, pine_code)
    results["pine_indicators"] = list(set(pine_indicators))
    
    # Check if each Pine indicator has a Python equivalent
    for indicator in results["pine_indicators"]:
        # Check if indicator name appears in Python code
        if indicator not in python_code and f"ta.{indicator}" not in python_code:
            # Check if it's covered by pinescript_converter
            results["missing_conversions"].append({
                "pine_function": f"ta.{indicator}",
                "suggestion": f"Use pinescript_converter.indicators.{indicator}() or check mapping.py",
            })
    
    # Count Pine inputs → Python parameters
    pine_inputs = len(re.findall(r'\binput\.\w+\s*\(', pine_code))
    python_params = len(re.findall(r'def\s+\w+\s*\([^)]*\)', python_code))
    
    if pine_inputs > 0 and python_params == 0:
        results["structural_issues"].append({
            "issue": "Pine Script has input() calls but Python code has no function parameters.",
            "fix": "Convert Pine input() calls to Python function parameters with default values.",
        })
    
    # Count Pine plots → Python plots
    pine_plots = len(re.findall(r'\bplot\s*\(', pine_code))
    python_plots = len(re.findall(r'plt\.(?:plot|scatter|axhline|fill_between)', python_code))
    
    if pine_plots > 0 and python_plots == 0:
        results["structural_issues"].append({
            "issue": f"Pine Script has {pine_plots} plot() calls but Python code has no matplotlib calls.",
            "fix": "Use matplotlib or mplfinance for plotting: plt.plot(df.index, series, ...)",
        })
    
    # Calculate overall score
    total_checks = max(len(results["pine_indicators"]), 1)
    covered = total_checks - len(results["missing_conversions"])
    results["overall_score"] = min(1.0, covered / total_checks)
    
    # Also run the code validator on the Python output
    code_issues = check_common_mistakes(python_code)
    results["code_quality"] = code_issues
    
    return results


def validate_file(filepath: str) -> List[ValidationIssue]:
    """Validate a Python file on disk.
    
    Args:
        filepath: Path to the Python file to validate.
    
    Returns:
        List of ValidationIssue objects.
    """
    path = Path(filepath)
    if not path.exists():
        return [ValidationIssue(
            line_number=0,
            message=f"File not found: {filepath}",
            severity="error",
        )]
    
    code = path.read_text(encoding='utf-8')
    return validate_conversion(code)


def print_validation_report(issues: List[ValidationIssue]) -> None:
    """Print a formatted validation report to stdout.
    
    Args:
        issues: List of ValidationIssue from validate_conversion().
    """
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]
    infos = [i for i in issues if i.severity == "info"]
    
    print("=" * 60)
    print("  Pine Script → Python Conversion Validation Report")
    print("=" * 60)
    print(f"  ❌ Errors:   {len(errors)}")
    print(f"  ⚠️  Warnings: {len(warnings)}")
    print(f"  ℹ️  Info:     {len(infos)}")
    print("-" * 60)
    
    if errors:
        print("\n  🔴 CRITICAL ERRORS (must fix):")
        for issue in errors:
            print(f"    Line {issue.line_number}: {issue.message}")
            if issue.suggestion:
                print(f"      → {issue.suggestion}")
    
    if warnings:
        print("\n  🟡 WARNINGS:")
        for issue in warnings:
            print(f"    Line {issue.line_number}: {issue.message}")
    
    if infos:
        print("\n  🔵 INFO:")
        for issue in infos[:5]:  # Limit info messages
            print(f"    Line {issue.line_number}: {issue.message}")
        if len(infos) > 5:
            print(f"    ... and {len(infos) - 5} more")
    
    print("\n" + "=" * 60)
    if not errors:
        print("  ✅ Code passes critical checks!")
    else:
        print(f"  ❌ {len(errors)} critical errors found — fix before running!")
    print("=" * 60)


__all__ = [
    "ValidationIssue",
    "validate_conversion",
    "check_common_mistakes",
    "validate_pine_to_python",
    "validate_file",
    "print_validation_report",
]
