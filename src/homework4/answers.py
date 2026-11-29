"""Formatting and comparison of exact answers, as the dataset writes them."""

from decimal import Decimal
from fractions import Fraction


def fraction(value: int | Fraction) -> str:
    """Format an exact value as an integer or a reduced common fraction.

    Any type other than int or Fraction, such as a float produced by dividing two
    int variables with `/`, raises TypeError.

    Args:
        value: Exact value.

    Returns:
        The integer for a whole value and `numerator/denominator` otherwise.
    """
    if not isinstance(value, int | Fraction):
        raise TypeError(f"Expected int or Fraction, got {type(value).__name__}")
    return str(Fraction(value))


def decimal(value: int | Fraction) -> str:
    """Format an exact value as an integer or a decimal with a dot separator.

    A value without a finite decimal form stays a common fraction. Any type other
    than int or Fraction raises TypeError.

    Args:
        value: Exact value.

    Returns:
        The integer for a whole value, the decimal for a value with a finite
        decimal form, and `numerator/denominator` otherwise.
    """
    common_fraction = fraction(value)
    exact_value = Fraction(value)
    denominator = exact_value.denominator
    while denominator % 2 == 0:
        denominator //= 2
    while denominator % 5 == 0:
        denominator //= 5
    if exact_value.is_integer() or denominator != 1:
        return common_fraction
    return f"{Decimal(exact_value.numerator) / Decimal(exact_value.denominator):f}"


def format_answer(value: int | Fraction, has_decimal: bool) -> str:
    """Format an exact value the way the dataset writes answers: a decimal when
    the problem contains a decimal number and a common fraction otherwise.

    Args:
        value: Exact value.
        has_decimal: Whether the problem statement contains a decimal number.

    Returns:
        The formatted answer.
    """
    return decimal(value) if has_decimal else fraction(value)
