"""Python programs that answer the problems: number masking, the program format
of the tools prompt, and the execution sandbox.

Every number of a statement becomes a variable, numbered in order of appearance
and separately per type: an integer becomes zN of type int, a common fraction
becomes zN/zM with its unreduced numerator and denominator as int, and a decimal
becomes dN holding its exact Fraction value. Superscript exponents such as the 3
in 8³ are not decimal digits and stay literal.
"""

import builtins
import fractions
import itertools
import math
import re
import signal
from fractions import Fraction
from types import FrameType

from homework4.answers import decimal, format_answer, fraction

NUMBER_PATTERN = re.compile(
    r"(?P<numerator>-?\d+)/(?P<denominator>\d+)"
    r"|(?P<decimal>-?\d+[.,]\d+)"
    r"|(?P<integer>-?\d+)"
)
PRINT_CALL_PATTERN = re.compile(r"\bprint\(")
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
PREIMPORTED_NAMES: dict[str, object] = {
    name: getattr(module, name)
    for module in (math, fractions)
    for name in getattr(module, "__all__", dir(module))
    if not name.startswith("_") and name != "pow"
}
EXECUTION_BUILTINS = {
    name: value for name, value in vars(builtins).items() if name != "print"
}


def find_numbers(statement: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace every number in a statement with its variable name.

    Args:
        statement: Problem statement with literal numbers.

    Returns:
        The masked statement and, in order of appearance, the variable names with
        the number text they replace. Decimal texts keep their own separator.
    """
    numbers: list[tuple[str, str]] = []
    integer_counter = itertools.count(1)
    decimal_counter = itertools.count(1)

    def replace_number(match: re.Match[str]) -> str:
        if match["decimal"]:
            name = f"d{next(decimal_counter)}"
            numbers.append((name, match["decimal"]))
            return name
        names = []
        for text in (match["integer"], match["numerator"], match["denominator"]):
            if text:
                name = f"z{next(integer_counter)}"
                numbers.append((name, text))
                names.append(name)
        return "/".join(names)

    return NUMBER_PATTERN.sub(replace_number, statement), numbers


def substitute_numbers(statement: str, texts: list[str]) -> str:
    """Put new number texts back into a statement at the spans of its numbers.

    The inverse of `find_numbers`: the texts replace the numbers in the order in
    which `find_numbers` lists them, and a common fraction takes two texts, its
    numerator and its denominator, which are joined by the slash again. With
    texts of the same types the variable numbering of the statement is unchanged.

    Args:
        statement: Problem statement with literal numbers.
        texts: One replacement text per variable of the statement.

    Returns:
        The statement with every number replaced by its new text.

    Raises:
        ValueError: The number of texts differs from the number of variables.
    """
    remaining = iter(texts)
    pieces: list[str] = []
    position = 0
    try:
        for match in NUMBER_PATTERN.finditer(statement):
            pieces.append(statement[position : match.start()])
            if match["numerator"]:
                pieces.append(f"{next(remaining)}/{next(remaining)}")
            else:
                pieces.append(next(remaining))
            position = match.end()
    except StopIteration:
        raise ValueError(f"Too few number texts for {statement!r}") from None
    if next(remaining, None) is not None:
        raise ValueError(f"Too many number texts for {statement!r}")
    pieces.append(statement[position:])
    return "".join(pieces)


def is_decimal_variable(name: str) -> bool:
    """Tell whether a variable name stands for a decimal number.

    Args:
        name: Variable name such as z1 or d1.

    Returns:
        Whether the name is a dN variable.
    """
    return name.startswith("d")


def mask_statement(statement: str) -> tuple[str, dict[str, int | Fraction], bool]:
    """Replace every number in a statement with variables.

    Args:
        statement: Problem statement with literal numbers.

    Returns:
        The masked statement, a mapping from variable name to its value, and whether
        any number in the statement is written as a decimal.
    """
    masked_statement, numbers = find_numbers(statement)
    variables: dict[str, int | Fraction] = {
        name: (
            Fraction(text.replace(",", ".")) if is_decimal_variable(name) else int(text)
        )
        for name, text in numbers
    }
    has_decimal = any(is_decimal_variable(name) for name in variables)
    return masked_statement, variables, has_decimal


def variables_header(statement: str) -> tuple[list[str], bool]:
    """Build the variables definition lines that the tools prompt asks for.

    Args:
        statement: Problem statement with literal numbers.

    Returns:
        Lines such as `z1 = 5` and `d1 = Fraction('12.56')` in order of appearance,
        and whether any of them defines a decimal.
    """
    _, numbers = find_numbers(statement)
    header = [
        (
            f"{name} = Fraction('{text.replace(',', '.')}')"
            if is_decimal_variable(name)
            else f"{name} = {int(text)}"
        )
        for name, text in numbers
    ]
    has_decimal = any(is_decimal_variable(name) for name, _ in numbers)
    return header, has_decimal


def build_program(statement: str, solution: str) -> str:
    """Turn a bare labelled solution into the full program the tools prompt asks for.

    Args:
        statement: Problem statement with literal numbers.
        solution: Labelled solution over the masked variables that reports its
            answer with exactly one print call; statements may be joined by "; ".

    Returns:
        Variables header, solution lines, and the print call replaced by decimal
        when the header defines a decimal and by fraction otherwise.

    Raises:
        ValueError: The solution does not have exactly one print call.
    """
    header, has_decimal = variables_header(statement)
    if len(PRINT_CALL_PATTERN.findall(solution)) != 1:
        raise ValueError(f"Expected exactly one print call in {solution!r}")
    output_function = "decimal" if has_decimal else "fraction"
    body = PRINT_CALL_PATTERN.sub(f"{output_function}(", solution).replace("; ", "\n")
    return "\n".join([*header, body])


def strip_reasoning(response: str) -> str:
    """Take the program out of a response that reasons first.

    Args:
        response: Model response, optionally starting with reasoning enclosed in
            <think> and </think>.

    Returns:
        The text after the last </think>; the whole response when it has no
        reasoning; and an empty string when a <think> is never closed, so that the
        response fails to execute.
    """
    if THINK_CLOSE in response:
        return response.rsplit(THINK_CLOSE, 1)[1].strip()
    if THINK_OPEN in response:
        return ""
    return response.strip()


def format_reasoning_response(reasoning: str, code: str) -> str:
    """Join reasoning and a program into one response that reasons first.

    Args:
        reasoning: Reasoning text without the think tags.
        code: Program in the tools prompt format.

    Returns:
        `<think>`, the reasoning, `</think>` and the program, one per line.
    """
    return f"{THINK_OPEN}\n{reasoning.strip()}\n{THINK_CLOSE}\n{code.strip()}"


def raise_timeout(signal_number: int, frame: FrameType | None) -> None:
    """Stop generated code that runs past its time limit.

    Args:
        signal_number: Number of the received signal.
        frame: Stack frame interrupted by the signal.
    """
    raise TimeoutError("Generated code exceeded its time limit")


def execute(code: str, names: dict[str, object], timeout: int | None = None) -> None:
    """Run generated code in the sandbox namespace.

    The code sees every public name of `math` and `fractions` except `math.pow`, as
    after their star imports, so the exact builtin `pow` stays available, the
    builtins without `print`, and `names`.

    Args:
        code: Python code.
        names: Further global names, such as variables or output functions.
        timeout: Seconds the code may run before SIGALRM stops it with
            TimeoutError; no limit when None. Needs the main thread.
    """
    namespace = {**PREIMPORTED_NAMES, "__builtins__": EXECUTION_BUILTINS, **names}
    if timeout is None:
        exec(code, namespace)
        return
    previous_handler = signal.signal(signal.SIGALRM, raise_timeout)
    signal.alarm(timeout)
    try:
        exec(code, namespace)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def execute_code(code: str, timeout: int) -> tuple[str | None, str | None]:
    """Run a program in the tools prompt format and collect the answers it reports.

    The program defines its own variables and reports with `fraction` or `decimal`,
    which record the value formatted by the functions of the same name. The names
    of this function and of the recording functions appear in error messages saved
    with the predictions, so they are kept stable.

    Args:
        code: Python code that calls `fraction` or `decimal`.
        timeout: Seconds the code may run.

    Returns:
        The recorded answers joined by newlines, or None when the code raised, and
        the representation of the raised error, or None on success.
    """
    printed_answers: list[str] = []

    def record_fraction(value: int | Fraction) -> None:
        printed_answers.append(fraction(value))

    def record_decimal(value: int | Fraction) -> None:
        printed_answers.append(decimal(value))

    try:
        execute(code, {"fraction": record_fraction, "decimal": record_decimal}, timeout)
    except Exception as error:
        return None, repr(error)
    return "\n".join(printed_answers), None


def run_print_solution(code: str, statement: str) -> list[str]:
    """Run a labelled solution with the numbers of its statement.

    The solution uses the masked variables of the statement and reports with
    `print`, whose value is formatted like the dataset answers.

    Args:
        code: Python code that uses the variables and calls `print`.
        statement: Problem statement with literal numbers.

    Returns:
        The formatted values of every `print` call, in call order.
    """
    _, variables, has_decimal = mask_statement(statement)
    printed_answers: list[str] = []

    def record_answer(value: int | Fraction) -> None:
        printed_answers.append(format_answer(value, has_decimal))

    execute(code, {**variables, "print": record_answer})
    return printed_answers
