"""Template-balanced synthetic training data for SFT, generated from the train split.

The masked statement of a problem (every number replaced by its variable, see
homework4.programs.find_numbers) is its template. Train is very unbalanced over
templates, so every template with fewer than K original rows is topped up to K
rows with variants of its own rows. A variant keeps the seed's words and program
body and redraws every number with the same shape: same type, number of digits,
decimal places, separator and sign, the same Ukrainian agreement class for
integers ("1 зошит", "2 зошити", "5 зошитів"), and the same pairwise order,
divisibility and common factor relations between the integers of the seed, so a
reducible fraction stays reducible. Its program is the new
variables header followed by the seed's unchanged body, and its answer is what
that program reports in the evaluation sandbox. A variant is kept only if the
program runs, reports one answer of the same kind and sign class as the seed
answer, re-masks to the same template, and its statement is new: not in train,
validation, test, or among the variants already accepted. Every template is
treated the same way.

Only the train split is read for generation. Of validation and test only the
statement column is read, for the exact-string decontamination. The output holds
every original row unchanged in file order, then the synthetic rows grouped by
template in order of first appearance, with the extra columns `source`
("original" or "synthetic") and `seed_id` (the row's own id for originals).
Generation is seeded and iterates in a fixed order, so reruns give the same file.

Usage:
    uv run python -m homework4.synthesize
    uv run python -m homework4.synthesize --min-per-template 16 --seed 2026
"""

import argparse
import heapq
import logging
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from homework4.config import SEED, SPLITTED_DIR, SYNTHETIC_DIR
from homework4.programs import (
    execute_code,
    find_numbers,
    is_decimal_variable,
    substitute_numbers,
    variables_header,
)
from homework4.runtime import setup_logging

logger = logging.getLogger(__name__)

DECONTAMINATION_SPLITS = ("validation", "test")
ANSWER_KIND_PATTERNS = {
    "integer": re.compile(r"-?\d+"),
    "fraction": re.compile(r"-?\d+/\d+"),
    "decimal": re.compile(r"-?\d+\.\d+"),
}
QUICK_TRIES = 32
ENUMERATION_LIMIT = 20_000


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the generator.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Top up every template of the train split to K rows with variants."
    )
    parser.add_argument("--input", type=Path, default=SPLITTED_DIR / "train.parquet")
    parser.add_argument("--output", type=Path, default=SYNTHETIC_DIR / "train.parquet")
    parser.add_argument(
        "--min-per-template",
        type=int,
        default=16,
        help="K: templates with fewer original rows are topped up to K rows.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=200,
        help="Draws per synthetic row before it is skipped as a shortfall.",
    )
    parser.add_argument("--execution-timeout", type=int, default=5)
    return parser.parse_args()


def agreement_class(value: int) -> str:
    """Tell which Ukrainian noun form follows an integer.

    Args:
        value: Integer; its sign does not matter.

    Returns:
        "one" (1, 21, 101, but not 11), "few" (2-4, 22-24, but not 12-14) or "many".
    """
    value = abs(value)
    if value % 10 == 1 and value % 100 != 11:
        return "one"
    if 2 <= value % 10 <= 4 and not 12 <= value % 100 <= 14:
        return "few"
    return "many"


@dataclass(frozen=True)
class IntegerShape:
    """What a redrawn integer keeps from the seed's integer.

    Attributes:
        sign: -1, 0 or 1; a zero stays zero.
        digits: Number of digits of the absolute value.
        agreement: Agreement class, see `agreement_class`.
    """

    sign: int
    digits: int
    agreement: str

    @classmethod
    def of(cls, text: str) -> "IntegerShape":
        """Describe the integer written as `text`."""
        value = int(text)
        return cls(
            sign=(value > 0) - (value < 0),
            digits=len(str(abs(value))),
            agreement=agreement_class(value),
        )

    def bounds(self) -> tuple[int, int]:
        """Smallest and largest integer with this sign and number of digits."""
        if self.sign == 0:
            return 0, 0
        smallest = 10 ** (self.digits - 1) if self.digits > 1 else 1
        largest = 10**self.digits - 1
        if self.sign > 0:
            return smallest, largest
        return -largest, -smallest

    def accepts(self, value: int) -> bool:
        """Tell whether `value` has this shape."""
        low, high = self.bounds()
        return low <= value <= high and agreement_class(value) == self.agreement


@dataclass(frozen=True)
class DecimalShape:
    """What a redrawn decimal keeps from the seed's decimal.

    Attributes:
        negative: Whether it has a minus sign.
        integer_digits: Digits of the integer part; 0 when the integer part is 0,
            which stays 0.
        places: Number of decimal places.
        separator: Decimal separator as written, "," or ".".
        last_zero: Whether the last decimal digit is 0, which then stays 0; a
            nonzero last digit stays nonzero.
    """

    negative: bool
    integer_digits: int
    places: int
    separator: str
    last_zero: bool

    @classmethod
    def of(cls, text: str) -> "DecimalShape":
        """Describe the decimal written as `text`."""
        separator = "," if "," in text else "."
        integer_part, fractional_part = text.lstrip("-").split(separator)
        return cls(
            negative=text.startswith("-"),
            integer_digits=0 if int(integer_part) == 0 else len(integer_part),
            places=len(fractional_part),
            separator=separator,
            last_zero=fractional_part.endswith("0"),
        )

    def draw(self, rng: random.Random) -> str:
        """Draw a decimal text of this shape."""
        if self.integer_digits == 0:
            integer_part = 0
        else:
            integer_part = rng.randint(
                10 ** (self.integer_digits - 1), 10**self.integer_digits - 1
            )
        head = (
            str(rng.randint(0, 10 ** (self.places - 1) - 1)).zfill(self.places - 1)
            if self.places > 1
            else ""
        )
        last = "0" if self.last_zero else str(rng.randint(1, 9))
        sign = "-" if self.negative else ""
        return f"{sign}{integer_part}{self.separator}{head}{last}"


@dataclass(frozen=True)
class Seed:
    """A train row prepared as the seed of variants.

    Attributes:
        row: The train row.
        template: Masked statement.
        names: Variable names in order of appearance.
        integer_positions: Positions in `names` of the integer variables.
        integer_values: Values of the integer variables, in that order.
        integer_shapes: Shapes of the integer variables, in that order.
        decimal_shapes: Shape per position of every decimal variable.
        placement_order: Order in which the integers are drawn, see
            `placement_order`.
        body: Program lines after the variables header.
        answer_kind: Kind of the seed answer, see `answer_kind`.
        nonnegative: Whether the seed answer is not negative.
    """

    row: dict[str, str]
    template: str
    names: tuple[str, ...]
    integer_positions: tuple[int, ...]
    integer_values: tuple[int, ...]
    integer_shapes: tuple[IntegerShape, ...]
    decimal_shapes: dict[int, DecimalShape]
    placement_order: tuple[int, ...]
    body: tuple[str, ...]
    answer_kind: str | None
    nonnegative: bool


def answer_kind(answer: str) -> str | None:
    """Tell how an answer is written.

    Args:
        answer: Answer as the sandbox or the dataset writes it.

    Returns:
        "integer", "fraction" (a/b) or "decimal" (dot separator), or None for
        anything else, such as several answers.
    """
    normalized = answer.replace(",", ".")
    for kind, pattern in ANSWER_KIND_PATTERNS.items():
        if pattern.fullmatch(normalized):
            return kind
    return None


def placement_order(values: tuple[int, ...]) -> tuple[int, ...]:
    """Order in which the integers of a variant are drawn.

    An integer is drawn after every integer of smaller absolute value that divides
    it in the seed, so a divisor is known when its multiples are drawn and they
    can be drawn as multiples of it directly. Otherwise integers keep their order
    of appearance, which splits the order intervals evenly.

    Args:
        values: Integer values of the seed in order of appearance.

    Returns:
        Positions into `values` in drawing order.
    """
    divisors_of = [
        {
            j
            for j, divisor in enumerate(values)
            if divisor != 0 and abs(divisor) < abs(value) and value % divisor == 0
        }
        for value in values
    ]
    waiting = [len(divisors) for divisors in divisors_of]
    ready = [i for i, count in enumerate(waiting) if count == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for k in range(len(values)):
            if i in divisors_of[k]:
                waiting[k] -= 1
                if waiting[k] == 0:
                    heapq.heappush(ready, k)
    return tuple(order)


def prepare_seed(row: dict[str, str]) -> Seed:
    """Analyse a train row for drawing variants of it.

    Args:
        row: Train row with statement, answer and response.

    Returns:
        The seed.

    Raises:
        ValueError: The program does not start with the statement's header.
    """
    template, numbers = find_numbers(row["statement"])
    header = variables_header(row["statement"])[0]
    lines = row["response"].split("\n")
    if lines[: len(header)] != header:
        raise ValueError(f"Row {row['id']} does not start with its variables header")
    integer_positions = tuple(
        position
        for position, (name, _) in enumerate(numbers)
        if not is_decimal_variable(name)
    )
    integer_values = tuple(int(numbers[position][1]) for position in integer_positions)
    return Seed(
        row=row,
        template=template,
        names=tuple(name for name, _ in numbers),
        integer_positions=integer_positions,
        integer_values=integer_values,
        integer_shapes=tuple(IntegerShape.of(numbers[p][1]) for p in integer_positions),
        decimal_shapes={
            position: DecimalShape.of(text)
            for position, (name, text) in enumerate(numbers)
            if is_decimal_variable(name)
        },
        placement_order=placement_order(integer_values),
        body=tuple(lines[len(header) :]),
        answer_kind=answer_kind(row["answer"]),
        nonnegative=not row["answer"].startswith("-"),
    )


def signed_divisors(value: int) -> list[int]:
    """Every divisor of a nonzero integer, negative and positive, ascending.

    Args:
        value: Nonzero integer.

    Returns:
        The divisors in ascending order.
    """
    value = abs(value)
    small = [d for d in range(1, math.isqrt(value) + 1) if value % d == 0]
    positive = sorted({*small, *(value // d for d in small)})
    return [-d for d in reversed(positive)] + positive


def draw_integer(
    rng: random.Random,
    low: int,
    high: int,
    step: int,
    divisor_of: int,
    valid,
) -> int | None:
    """Draw an integer in [low, high] that is a multiple of `step`, divides
    `divisor_of` when it is nonzero, and passes `valid`.

    Tries random multiples first and enumerates every candidate when that fails
    and there are at most ENUMERATION_LIMIT of them, so a draw fails only when
    no candidate exists or the range is too large to enumerate.

    Args:
        rng: Random number generator.
        low: Smallest allowed value.
        high: Largest allowed value.
        step: Positive integer the value must be a multiple of.
        divisor_of: Integer the value must divide; no constraint when 0.
        valid: Predicate for the remaining constraints.

    Returns:
        The drawn integer, or None when none was found.
    """
    if low > high:
        return None
    if divisor_of:
        candidates = [
            d
            for d in signed_divisors(divisor_of)
            if low <= d <= high and d % step == 0 and valid(d)
        ]
        return rng.choice(candidates) if candidates else None
    first, last = -(-low // step), high // step
    if first > last:
        return None
    for _ in range(QUICK_TRIES):
        value = step * rng.randint(first, last)
        if valid(value):
            return value
    if last - first + 1 > ENUMERATION_LIMIT:
        return None
    candidates = [step * k for k in range(first, last + 1) if valid(step * k)]
    return rng.choice(candidates) if candidates else None


def draw_integers(
    rng: random.Random, seed: Seed, keep_divisibility: bool
) -> list[int] | None:
    """Draw new integers with the seed's shapes and pairwise relations.

    For every pair (a, b) of integers the sign of a - b is kept, which keeps equal
    numbers equal, and with `keep_divisibility` also whether a % b == 0 for
    nonzero b and whether gcd(a, b) > 1 for nonzero a and b, which keeps a
    reducible fraction reducible and a coprime pair coprime. The integers are
    drawn one by one in the seed's placement order, each within the interval and
    divisibility constraints left by the integers already drawn.

    Args:
        rng: Random number generator.
        seed: Seed of the variant.
        keep_divisibility: Whether to keep the divisibility and common factor
            relations.

    Returns:
        New integer values in order of appearance, or None when a draw failed.
    """
    values = seed.integer_values
    drawn: dict[int, int] = {}
    for i in seed.placement_order:
        shape = seed.integer_shapes[i]
        low, high = shape.bounds()
        step, divisor_of = 1, 0
        multiple_of, not_multiple_of, divides, not_divides = [], [], [], []
        shares_factor, coprime = [], []
        for j, other in drawn.items():
            order = (values[i] > values[j]) - (values[i] < values[j])
            if order == 0:
                low, high = max(low, other), min(high, other)
            elif order > 0:
                low = max(low, other + 1)
            else:
                high = min(high, other - 1)
            if not keep_divisibility:
                continue
            if values[j] != 0:
                (multiple_of if values[i] % values[j] == 0 else not_multiple_of).append(
                    other
                )
            if values[i] != 0:
                (divides if values[j] % values[i] == 0 else not_divides).append(other)
            if values[i] != 0 and values[j] != 0:
                common = math.gcd(values[i], values[j]) > 1
                (shares_factor if common else coprime).append(other)
        for other in multiple_of:
            step = math.lcm(step, abs(other))
        for other in divides:
            divisor_of = math.gcd(divisor_of, other)

        def valid(value: int) -> bool:
            return (
                shape.accepts(value)
                and all(value % other != 0 for other in not_multiple_of)
                and (value == 0 or all(other % value != 0 for other in not_divides))
                and all(math.gcd(value, other) > 1 for other in shares_factor)
                and all(math.gcd(value, other) == 1 for other in coprime)
            )

        value = draw_integer(rng, low, high, step, divisor_of, valid)
        if value is None:
            return None
        drawn[i] = value
    return [drawn[i] for i in range(len(values))]


def draw_texts(
    rng: random.Random, seed: Seed, keep_divisibility: bool
) -> list[str] | None:
    """Draw the number texts of one variant.

    Args:
        rng: Random number generator.
        seed: Seed of the variant.
        keep_divisibility: Whether to keep the divisibility and common factor
            relations of integers.

    Returns:
        One text per variable in order of appearance, or None when the integers
        could not be drawn.
    """
    integers = draw_integers(rng, seed, keep_divisibility)
    if integers is None:
        return None
    texts = [""] * len(seed.names)
    for position, value in zip(seed.integer_positions, integers):
        texts[position] = str(value)
    for position, shape in seed.decimal_shapes.items():
        texts[position] = shape.draw(rng)
    return texts


def check_variant(
    seed: Seed, statement: str, seen: set[str], timeout: int
) -> tuple[str | None, str | None, str | None]:
    """Build the program of a variant and check whether it is acceptable.

    Args:
        seed: Seed of the variant.
        statement: Statement of the variant.
        seen: Statements of train, validation, test and accepted variants.
        timeout: Seconds the program may run.

    Returns:
        The program, the answer and None when the variant is accepted, otherwise
        None, None and the rejection reason.
    """
    if find_numbers(statement)[0] != seed.template:
        return None, None, "different template"
    if statement in seen:
        return None, None, "duplicate statement"
    program = "\n".join([*variables_header(statement)[0], *seed.body])
    answer, error = execute_code(program, timeout)
    if answer is None:
        reason = "timeout" if error is not None and "TimeoutError" in error else "error"
        return None, None, f"execution {reason}"
    if answer == "" or "\n" in answer:
        return None, None, "not exactly one answer"
    if answer_kind(answer) != seed.answer_kind:
        return (
            None,
            None,
            f"answer kind {answer_kind(answer)} instead of {seed.answer_kind}",
        )
    if seed.nonnegative and answer.startswith("-"):
        return None, None, "negative answer"
    return program, answer, None


def main() -> None:
    """Generate the variants, log the statistics and write the output."""
    setup_logging()
    arguments = parse_arguments()
    target = arguments.min_per_template
    rng = random.Random(arguments.seed)

    train = pl.read_parquet(arguments.input)
    seen = set(train["statement"])
    for split_name in DECONTAMINATION_SPLITS:
        path = arguments.input.parent / f"{split_name}.parquet"
        seen.update(pl.read_parquet(path, columns=["statement"])["statement"])
    logger.info("Decontaminating against %d distinct statements", len(seen))

    templates: dict[str, list[Seed]] = {}
    for row in train.iter_rows(named=True):
        seed = prepare_seed(row)
        templates.setdefault(seed.template, []).append(seed)

    synthetic_rows: list[dict[str, str]] = []
    variants_per_seed: Counter[str] = Counter()
    rejections: Counter[str] = Counter()
    attempts_per_skill: Counter[str] = Counter()
    accepted_per_skill: Counter[str] = Counter()
    shortfalls: dict[str, int] = {}
    relaxed_slots: Counter[str] = Counter()
    relax_after = max(1, arguments.max_attempts // 2)
    for template, seeds in templates.items():
        quota = max(0, target - len(seeds))
        for slot in range(quota):
            seed = seeds[slot % len(seeds)]
            skill = seed.row["skill"]
            keep_divisibility = True
            sampling_failures = 0
            for _ in range(arguments.max_attempts):
                attempts_per_skill[skill] += 1
                texts = draw_texts(rng, seed, keep_divisibility)
                if texts is None:
                    rejections["no numbers satisfy the relations"] += 1
                    sampling_failures += 1
                    if keep_divisibility and sampling_failures >= relax_after:
                        keep_divisibility = False
                        relaxed_slots[template] += 1
                        logger.warning(
                            "Relaxing divisibility and common factors for a variant of "
                            "%s (%s) after %d "
                            "failed draws: %r",
                            seed.row["id"],
                            skill,
                            sampling_failures,
                            template,
                        )
                    continue
                statement = substitute_numbers(seed.row["statement"], texts)
                program, answer, reason = check_variant(
                    seed, statement, seen, arguments.execution_timeout
                )
                if reason is not None:
                    rejections[reason] += 1
                    continue
                seen.add(statement)
                variants_per_seed[seed.row["id"]] += 1
                accepted_per_skill[skill] += 1
                synthetic_rows.append(
                    {
                        "id": f"{seed.row['id']}-s{variants_per_seed[seed.row['id']]}",
                        "skill": skill,
                        "skill_title": seed.row["skill_title"],
                        "statement": statement,
                        "answer": answer,
                        "response": program,
                        "source": "synthetic",
                        "seed_id": seed.row["id"],
                    }
                )
                break
            else:
                shortfalls[template] = shortfalls.get(template, 0) + 1

    originals = train.with_columns(
        pl.lit("original").alias("source"), pl.col("id").alias("seed_id")
    )
    output = pl.concat(
        [originals, pl.DataFrame(synthetic_rows, schema=originals.schema)]
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(arguments.output)

    total_attempts = sum(attempts_per_skill.values())
    logger.info(
        "Wrote %d rows to %s: %d original, %d synthetic, %d templates, K = %d",
        output.height,
        arguments.output,
        train.height,
        len(synthetic_rows),
        len(templates),
        target,
    )
    logger.info(
        "Acceptance %d of %d draws (%.1f%%)",
        len(synthetic_rows),
        total_attempts,
        100 * len(synthetic_rows) / max(1, total_attempts),
    )
    for skill in sorted(attempts_per_skill):
        logger.info(
            "  %-12s accepted %4d of %6d draws (%.1f%%)",
            skill,
            accepted_per_skill[skill],
            attempts_per_skill[skill],
            100 * accepted_per_skill[skill] / attempts_per_skill[skill],
        )
    logger.info("Rejection reasons:")
    for reason, count in rejections.most_common():
        logger.info("  %6d %s", count, reason)
    if relaxed_slots:
        logger.warning(
            "Divisibility and common factors relaxed for %d variants of %d templates",
            sum(relaxed_slots.values()),
            len(relaxed_slots),
        )
    logger.info(
        "Templates below K = %d: %d, shortfall %d rows",
        target,
        len(shortfalls),
        sum(shortfalls.values()),
    )
    for template, shortfall in shortfalls.items():
        seed = templates[template][0]
        logger.info(
            "  %s: %d of %d rows, %d short: %r",
            seed.row["skill"],
            target - shortfall,
            target,
            shortfall,
            template,
        )


if __name__ == "__main__":
    main()
