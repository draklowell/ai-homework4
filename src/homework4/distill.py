"""Distill reasoning traces from a Qwen thinking model into the synthetic train set.

Every problem of data/synthethic/train.parquet is sent with the tools system prompt,
exactly as Gemma sees it, to a Qwen model that thinks before it answers: by
default Qwen/Qwen3.8-27B-FP8 under vLLM on one Modal H100
(homework4.modal_app.ReasoningTeacher), sent in chunks to one warm container.
The reasoning and final program of every problem are appended to a raw JSONL log
per teacher model, which makes the run resumable. A row is kept for
training only when the reasoning finished within the budget and the program, run
in the evaluation sandbox, reports the expected answer. Kept rows get the response
`<think>\\n{reasoning}\\n</think>\\n{program}`, with Qwen's own program.

Synthetic rows whose program takes `isqrt` of a number that is not a perfect
square have wrong answers (a square of area 62 does not have side 7), so they are
left out before labelling.

Usage:
    uv run python -m homework4.distill --limit 20     # pilot
    uv run python -m homework4.distill                # every row, resumable
    uv run python -m homework4.distill --build-only   # rebuild the parquet only
"""

import argparse
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path

import polars as pl

from homework4.config import MODEL_NAMES, PROMPTS_DIR, SEED, SYNTHETIC_DIR
from homework4.programs import (
    PRINT_CALL_PATTERN,
    execute,
    execute_code,
    format_reasoning_response,
    variables_header,
)
from homework4.runtime import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen3.8-27B-FP8"
DISTILLED_DIR = Path("data/distilled")
OUTPUT_CALL_PATTERN = re.compile(r"(?<![\w.])(?:fraction|decimal)\(")
HEADER_LINE_PATTERN = re.compile(r"^[zd]\d+ = ")
# Self-corrections; together with a long trace they mark dithering, such as a trace
# that computes the same rounding three times and debates the prompt's rules.
SELF_CORRECTION_PATTERN = re.compile(r"\b(?:Wait|Actually|Hmm|reconsider)\b")


class InexactSquareRoot(ValueError):
    """Raised by `strict_isqrt` for a number that is not a perfect square."""


def strict_isqrt(value: int) -> int:
    """Integer square root that refuses numbers which are not perfect squares.

    Args:
        value: Non-negative integer.

    Returns:
        The exact square root.

    Raises:
        InexactSquareRoot: The value is not a perfect square.
    """
    root = math.isqrt(value)
    if root * root != value:
        raise InexactSquareRoot(f"{value} is not a perfect square")
    return root


def has_inexact_isqrt(program: str) -> bool:
    """Tell whether a tools program takes `isqrt` of a non-square number.

    Args:
        program: Program in the tools prompt format.

    Returns:
        Whether running it with a strict `isqrt` fails for that reason.
    """
    try:
        execute(
            program,
            {
                "isqrt": strict_isqrt,
                "fraction": lambda value: None,
                "decimal": lambda value: None,
            },
        )
    except InexactSquareRoot:
        return True
    return False


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the distillation script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Label the synthetic train set with Qwen reasoning traces."
    )
    parser.add_argument("--input", type=Path, default=SYNTHETIC_DIR / "train.parquet")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Teacher model.")
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="Raw JSONL log; data/distilled/raw/{model}.jsonl when omitted.",
    )
    parser.add_argument("--output", type=Path, default=DISTILLED_DIR / "train.parquet")
    parser.add_argument("--system-prompt", type=Path, default=PROMPTS_DIR / "tools.txt")
    parser.add_argument(
        "--reasoning-budget",
        type=int,
        default=1024,
        help="Most reasoning tokens a kept row may have, by Qwen and by Gemma count.",
    )
    parser.add_argument(
        "--answer-budget",
        type=int,
        default=512,
        help="Tokens allowed after the reasoning; max_tokens is the sum of both budgets.",
    )
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--max-dithering-chars",
        type=int,
        default=643,
        help=(
            "Drop traces that correct themselves (Wait, Actually, ...) and are longer "
            "than this many characters; 643 is the 95th percentile of Qwen3.8-27B "
            "traces. 0 keeps them all."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Problems per remote call; the log is written per chunk.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Label a seeded random sample of N rows.",
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Rebuild the training parquet from the raw log without the teacher.",
    )
    arguments = parser.parse_args()
    if arguments.raw_output is None:
        arguments.raw_output = (
            DISTILLED_DIR / "raw" / f"{arguments.model.replace('/', '__')}.jsonl"
        )
    return arguments


def read_raw(path: Path) -> dict[str, dict]:
    """Read the raw log, the last record of each id winning.

    Args:
        path: JSONL file of request records.

    Returns:
        Mapping from id to its record.
    """
    if not path.exists():
        return {}
    records = {}
    for line in path.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["id"]] = record
    return records


def label(arguments: argparse.Namespace, rows: pl.DataFrame) -> None:
    """Answer every row that is not in the raw log yet with the vLLM teacher.

    Chunks go to one warm Modal container in turn; each finished chunk is
    appended to the log.

    Args:
        arguments: Parsed command line arguments.
        rows: Rows to label, with `id` and `statement`.
    """
    import modal

    from homework4.modal_app import ReasoningTeacher, app

    done = read_raw(arguments.raw_output)
    pending = (
        rows.filter(~pl.col("id").is_in(list(done)))
        .select("id", "statement")
        .to_dicts()
    )
    logger.info(
        "%d rows pending, %d already in %s",
        len(pending),
        len(done),
        arguments.raw_output,
    )
    if not pending:
        return
    system_prompt = arguments.system_prompt.read_text()
    arguments.raw_output.parent.mkdir(parents=True, exist_ok=True)
    with modal.enable_output(), app.run(), arguments.raw_output.open("a") as log:
        teacher = ReasoningTeacher(model=arguments.model)
        for start in range(0, len(pending), arguments.chunk_size):
            chunk = pending[start : start + arguments.chunk_size]
            records = teacher.generate.remote(
                system_prompt,
                chunk,
                arguments.reasoning_budget + arguments.answer_budget,
                arguments.reasoning_effort,
                SEED,
            )
            for record in records:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            logger.info("Labeled %d of %d rows", start + len(chunk), len(pending))


def count_gemma_tokens(texts: list[str]) -> list[int]:
    """Count tokens with the Gemma tokenizer used in training.

    Args:
        texts: Texts to count.

    Returns:
        Token count of each text.
    """
    from transformers import GemmaTokenizer

    tokenizer = GemmaTokenizer.from_pretrained(MODEL_NAMES["gemma"])
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def drop_reason(row: dict, budget: int, max_dithering_chars: int) -> str | None:
    """Decide whether a labelled row is kept, executing its program.

    Args:
        row: Synthetic row joined with its raw record and Gemma reasoning length.
        budget: Most reasoning tokens a kept row may have.
        max_dithering_chars: Longest self-correcting trace that is kept; 0 keeps
            every length.

    Returns:
        Why the row is dropped, or None when it is kept.
    """
    usage = row["usage"] or {}
    qwen_reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
        "reasoning_tokens"
    ) or 0
    content = row["content"]
    if row["finish_reason"] == "length":
        return "truncated"
    if not row["reasoning"]:
        return "no reasoning"
    if max(qwen_reasoning_tokens, row["gemma_reasoning_tokens"]) > budget:
        return "reasoning over budget"
    if (
        max_dithering_chars
        and len(row["reasoning"]) > max_dithering_chars
        and SELF_CORRECTION_PATTERN.search(row["reasoning"])
    ):
        return "long dithering"
    if (
        PRINT_CALL_PATTERN.search(content)
        or len(OUTPUT_CALL_PATTERN.findall(content)) != 1
    ):
        return "not tools format"
    prediction, error = execute_code(content, timeout=5)
    if error is not None:
        return "execution error"
    if prediction != row["answer"]:
        return "wrong answer"
    return None


def build(arguments: argparse.Namespace, rows: pl.DataFrame) -> None:
    """Filter the labelled rows and write the training parquet.

    Args:
        arguments: Parsed command line arguments.
        rows: Rows that were sent for labelling.
    """
    records = read_raw(arguments.raw_output)
    labelled = rows.filter(pl.col("id").is_in(list(records))).to_dicts()
    if not labelled:
        logger.warning("Nothing labelled yet in %s", arguments.raw_output)
        return
    for row in labelled:
        record = records[row["id"]]
        row.update(
            reasoning=record["reasoning"],
            content=record["content"],
            finish_reason=record["finish_reason"],
            usage=record["usage"],
        )
    for row, count in zip(
        labelled,
        count_gemma_tokens([row["reasoning"] for row in labelled]),
        strict=True,
    ):
        row["gemma_reasoning_tokens"] = count

    reasons: Counter[str] = Counter()
    kept = []
    for row in labelled:
        reason = drop_reason(
            row, arguments.reasoning_budget, arguments.max_dithering_chars
        )
        if reason is not None:
            reasons[reason] += 1
            continue
        kept.append(
            {
                **{name: row[name] for name in rows.columns if name != "response"},
                "response": format_reasoning_response(row["reasoning"], row["content"]),
                "reasoning": row["reasoning"],
                "code": row["content"],
                "response_original": row["response"],
                "gemma_reasoning_tokens": row["gemma_reasoning_tokens"],
            }
        )

    header_mismatches = sum(
        [line for line in row["code"].splitlines() if HEADER_LINE_PATTERN.match(line)]
        != variables_header(row["statement"])[0]
        for row in kept
    )
    logger.info(
        "Labelled %d rows: kept %d, dropped %s",
        len(labelled),
        len(kept),
        dict(reasons.most_common()),
    )
    if not kept:
        return
    dataset = pl.DataFrame(kept)
    lengths = dataset["gemma_reasoning_tokens"]
    logger.info(
        "Kept reasoning length in Gemma tokens: mean %.0f, median %.0f, max %d",
        lengths.mean(),
        lengths.median(),
        lengths.max(),
    )
    logger.info(
        "Qwen program equals the original program in %d of %d kept rows; %d kept "
        "programs define other variables than the canonical header (extra constants "
        "or numbered exponents), with the right answer",
        (dataset["code"] == dataset["response_original"].str.strip_chars()).sum(),
        dataset.height,
        header_mismatches,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_parquet(arguments.output)
    logger.info("Saved %d training rows to %s", dataset.height, arguments.output)


def main() -> None:
    """Label the synthetic rows with Qwen reasoning, then build the training set."""
    setup_logging()
    arguments = parse_arguments()
    data = pl.read_parquet(arguments.input)
    invalid = [has_inexact_isqrt(program) for program in data["response"]]
    rows = data.filter(~pl.Series(invalid))
    logger.info(
        "Left out %d rows that take isqrt of a non-square, %d rows remain",
        sum(invalid),
        rows.height,
    )
    if arguments.limit is not None:
        # A seeded random sample, so a pilot sees original and synthetic rows of
        # many skills; the full run later skips the ids already in the raw log.
        rows = rows.sample(arguments.limit, seed=SEED)
    if not arguments.build_only:
        label(arguments, rows)
    build(arguments, rows)


if __name__ == "__main__":
    main()
