"""Distill reasoning traces from a Qwen thinking model into the synthetic train set.

Every problem of data/synthethic/train.parquet is sent with the tools system prompt,
exactly as Gemma sees it, to a Qwen model that thinks before it answers. Two
backends serve the teacher:
    modal-vllm (default)  Qwen/Qwen3.8-27B-FP8 under vLLM on one Modal H100
                          (homework4.modal_app.ReasoningTeacher), billed per GPU
                          second, sent in chunks to one warm container.
    api                   Qwen/Qwen3.8-2.4T-A95B on a Modal Shared Endpoint (Model
                          API), billed per token; needs a payment method, plan
                          credits do not apply, and MODAL_QWEN_URL,
                          MODAL_PROXY_TOKEN_ID and MODAL_PROXY_TOKEN_SECRET.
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
    uv run python -m homework4.distill --backend api  # Qwen3.8-Max per token
"""

import argparse
import json
import logging
import math
import random
import re
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import polars as pl
from decouple import config
from openai import OpenAI, RateLimitError

from homework4.answers import is_correct
from homework4.config import MODEL_NAMES, PROMPTS_DIR, SEED, SYNTHETIC_DIR
from homework4.programs import (
    PRINT_CALL_PATTERN,
    THINK_CLOSE,
    THINK_OPEN,
    execute,
    execute_code,
    format_reasoning_response,
    variables_header,
)
from homework4.runtime import setup_logging

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {"modal-vllm": "Qwen/Qwen3.8-27B-FP8", "api": "Qwen/Qwen3.8-2.4T-A95B"}
DISTILLED_DIR = Path("data/distilled")
# Modal Model API prices of Qwen3.8-Max in dollars per million tokens.
PRICE_INPUT = 2.0
PRICE_CACHED_INPUT = 0.25
PRICE_OUTPUT = 6.0
# Sampling parameters recommended by the model card.
SAMPLING = {"temperature": 1.0, "top_p": 0.95}
SAMPLING_EXTRA = {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}
OUTPUT_CALL_PATTERN = re.compile(r"(?<![\w.])(?:fraction|decimal)\(")
HEADER_LINE_PATTERN = re.compile(r"^[zd]\d+ = ")
# Self-corrections; together with a long trace they mark dithering, such as a trace
# that computes the same rounding three times and debates the prompt's rules.
SELF_CORRECTION_PATTERN = re.compile(r"\b(?:Wait|Actually|Hmm|reconsider)\b")
# The Shared Endpoint answers 429 above the workspace concurrency limit; such
# requests are retried with exponential backoff and jitter, capped at a minute.
RATE_LIMIT_RETRIES = 30
RATE_LIMIT_MAX_DELAY = 60.0


class BillingError(RuntimeError):
    """The endpoint refuses requests until billing is fixed; retrying cannot help."""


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
    parser.add_argument(
        "--backend",
        choices=list(DEFAULT_MODELS),
        default="modal-vllm",
        help="Self-hosted vLLM on a Modal GPU, or the per-token Modal Shared Endpoint.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Teacher model; the backend's default when omitted.",
    )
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
        "--workers",
        type=int,
        default=4,
        help="api backend: requests in flight, at most the endpoint concurrency limit.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="modal-vllm backend: problems per remote call; the log is written per chunk.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Label a seeded random sample of N rows.",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=10.0,
        help=(
            "Stop sending requests once the estimated spend of this run exceeds it "
            "(tokens for api, GPU time for modal-vllm)."
        ),
    )
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Rebuild the training parquet from the raw log without API calls.",
    )
    arguments = parser.parse_args()
    arguments.model = arguments.model or DEFAULT_MODELS[arguments.backend]
    if arguments.raw_output is None:
        arguments.raw_output = (
            DISTILLED_DIR / "raw" / f"{arguments.model.replace('/', '__')}.jsonl"
        )
    return arguments


def make_qwen_client() -> OpenAI:
    """Create a client of the Modal Shared Endpoint, authenticated by Proxy Token.

    Returns:
        OpenAI compatible client; it retries 5xx and connection errors, and
        `request_reasoning` retries 429 with a longer backoff.
    """
    token = f"{config('MODAL_PROXY_TOKEN_ID')}.{config('MODAL_PROXY_TOKEN_SECRET')}"
    return OpenAI(
        base_url=f"{config('MODAL_QWEN_URL').rstrip('/')}/v1",
        api_key=token,
        max_retries=4,
        timeout=600,
    )


def request_reasoning(
    client: OpenAI, arguments: argparse.Namespace, system_prompt: str, row: dict
) -> dict:
    """Ask Qwen to answer one problem and return its reasoning and program.

    Runs in a worker thread, so nothing here executes generated code.

    Args:
        client: Client of the endpoint.
        arguments: Parsed command line arguments.
        system_prompt: tools.txt system prompt.
        row: Row with `id` and `statement`.

    Returns:
        Record with id, reasoning, content, finish_reason and usage.
    """
    for attempt in range(RATE_LIMIT_RETRIES):
        try:
            completion = client.chat.completions.create(
                model=arguments.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row["statement"]},
                ],
                max_tokens=arguments.reasoning_budget + arguments.answer_budget,
                reasoning_effort=arguments.reasoning_effort,
                seed=SEED,
                extra_body=SAMPLING_EXTRA,
                **SAMPLING,
            )
            break
        except RateLimitError as error:
            # Modal also answers 429 when the workspace cannot pay for Shared
            # Endpoint usage, e.g. "Plan credits cannot be applied ...".
            body = error.response.text if error.response is not None else ""
            if any(
                word in body.lower() for word in ("credit", "payment", "spend limit")
            ):
                raise BillingError(body) from error
            if attempt == RATE_LIMIT_RETRIES - 1:
                raise
            delay = min(RATE_LIMIT_MAX_DELAY, 2.0**attempt)
            time.sleep(delay * random.uniform(0.5, 1.0))
    choice = completion.choices[0]
    message = choice.message
    extra = message.model_extra or {}
    reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
    content = message.content or ""
    if not reasoning and THINK_CLOSE in content:
        reasoning, content = content.split(THINK_CLOSE, 1)
        reasoning = reasoning.replace(THINK_OPEN, "")
    return {
        "id": row["id"],
        "reasoning": reasoning.strip(),
        "content": content.strip(),
        "finish_reason": choice.finish_reason,
        "usage": completion.usage.model_dump() if completion.usage else {},
    }


def record_cost(usage: dict) -> float:
    """Estimate the price of one request from its token usage.

    Args:
        usage: Usage object of the completion as a dict.

    Returns:
        Dollars.
    """
    prompt_tokens = usage.get("prompt_tokens") or 0
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    return (
        (prompt_tokens - cached_tokens) * PRICE_INPUT
        + cached_tokens * PRICE_CACHED_INPUT
        + completion_tokens * PRICE_OUTPUT
    ) / 1e6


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


def label_vllm(arguments: argparse.Namespace, rows: pl.DataFrame) -> None:
    """Answer every row that is not in the raw log yet with the vLLM teacher.

    Chunks go to one warm Modal container in turn; each finished chunk is
    appended to the log, and the GPU time of the call, the model load included,
    is spread over its records as their cost.

    Args:
        arguments: Parsed command line arguments.
        rows: Rows to label, with `id` and `statement`.
    """
    import modal

    from homework4.modal_app import TEACHER_GPU_DOLLARS_PER_HOUR, ReasoningTeacher, app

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
    spent = 0.0
    with modal.enable_output(), app.run(), arguments.raw_output.open("a") as log:
        teacher = ReasoningTeacher(model=arguments.model)
        for start in range(0, len(pending), arguments.chunk_size):
            if spent > arguments.max_cost:
                logger.warning(
                    "Stopped: estimated spend $%.2f exceeds --max-cost", spent
                )
                break
            chunk = pending[start : start + arguments.chunk_size]
            started = time.monotonic()
            records = teacher.generate.remote(
                system_prompt,
                chunk,
                arguments.reasoning_budget + arguments.answer_budget,
                arguments.reasoning_effort,
                SEED,
            )
            cost = (time.monotonic() - started) / 3600 * TEACHER_GPU_DOLLARS_PER_HOUR
            spent += cost
            for record in records:
                record["cost"] = cost / len(records)
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            logger.info(
                "Labeled %d of %d rows, chunk took $%.2f, estimated spend $%.2f",
                start + len(chunk),
                len(pending),
                cost,
                spent,
            )


def label(arguments: argparse.Namespace, rows: pl.DataFrame) -> None:
    """Send every row that is not in the raw log yet and append the results.

    Records are written from the main thread as the requests finish, so an
    interrupted run loses at most the requests in flight.

    Args:
        arguments: Parsed command line arguments.
        rows: Rows to label, with `id` and `statement`.
    """
    done = read_raw(arguments.raw_output)
    pending = rows.filter(~pl.col("id").is_in(list(done))).to_dicts()
    logger.info(
        "%d rows pending, %d already in %s",
        len(pending),
        len(done),
        arguments.raw_output,
    )
    if not pending:
        return
    client = make_qwen_client()
    system_prompt = arguments.system_prompt.read_text()
    arguments.raw_output.parent.mkdir(parents=True, exist_ok=True)

    spent = 0.0
    finished = 0
    stopped = False
    failures: Counter[str] = Counter()
    queue = iter(pending)
    with (
        ThreadPoolExecutor(arguments.workers) as pool,
        arguments.raw_output.open("a") as log,
    ):
        running: set[Future] = set()

        def submit_next() -> None:
            row = next(queue, None)
            if row is not None:
                running.add(
                    pool.submit(
                        request_reasoning, client, arguments, system_prompt, row
                    )
                )

        for _ in range(arguments.workers):
            submit_next()
        while running:
            completed, running_left = wait(running, return_when=FIRST_COMPLETED)
            running = set(running_left)
            for future in completed:
                try:
                    record = future.result()
                except BillingError as error:
                    logger.error("Stopping, the endpoint refuses billing: %s", error)
                    stopped = True
                    continue
                except Exception as error:
                    failures[type(error).__name__] += 1
                    logger.warning("Request failed: %r", error)
                else:
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    spent += record_cost(record["usage"])
                    finished += 1
                if stopped or spent > arguments.max_cost:
                    continue
                submit_next()
            if finished and finished % 100 == 0:
                logger.info(
                    "Labeled %d of %d, estimated spend $%.2f",
                    finished,
                    len(pending),
                    spent,
                )
        if spent > arguments.max_cost:
            logger.warning("Stopped: estimated spend $%.2f exceeds --max-cost", spent)
    logger.info(
        "Labeled %d rows in this run, estimated spend $%.2f, failed requests %s",
        finished,
        spent,
        dict(failures),
    )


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
    if not is_correct(prediction, row["answer"]):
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
            cost=record.get("cost"),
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
    usages = [row["usage"] or {} for row in labelled]
    # Records of the vLLM backend carry their share of GPU time; API records are
    # priced from their tokens.
    total_cost = sum(
        row["cost"] if row["cost"] is not None else record_cost(row["usage"] or {})
        for row in labelled
    )
    logger.info(
        "Labelled %d rows: kept %d, dropped %s",
        len(labelled),
        len(kept),
        dict(reasons.most_common()),
    )
    logger.info(
        "Tokens: prompt %d (cached %d), completion %d (reasoning %d); estimated cost $%.4f "
        "($%.5f per row)",
        sum(usage.get("prompt_tokens") or 0 for usage in usages),
        sum(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            for usage in usages
        ),
        sum(usage.get("completion_tokens") or 0 for usage in usages),
        sum(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            for usage in usages
        ),
        total_cost,
        total_cost / len(labelled),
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
        if arguments.backend == "modal-vllm":
            label_vllm(arguments, rows)
        else:
            label(arguments, rows)
    build(arguments, rows)


if __name__ == "__main__":
    main()
