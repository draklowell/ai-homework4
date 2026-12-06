"""Answer problems with one model and several prompting methods.

The model runs locally in bfloat16 with greedy decoding and deterministic CUDA
kernels on the first visible GPU, optionally with a merged LoRA adapter. Each
prompting method writes {output_dir}/{method}_{model}/:
    {split}.csv       for labelled splits: id, answer, prediction, error, response
    submission.csv    for test: id, answer
    test.csv          for test: id, prediction, error, response (raw responses)
Responses of the tools method are executed in the sandbox of homework4.programs,
those of tools-think after removing their <think>...</think> reasoning; the others
are taken as the answer after stripping whitespace.

Usage:
    uv run python -m homework4.evaluate --model gemma
    uv run python -m homework4.evaluate --model gemma --methods tools \
        --splits validation test --adapter results/sft/lora-r16/adapter \
        --output-dir results/sft/lora-r16
"""

import argparse
import logging
from pathlib import Path

import polars as pl

from homework4.config import MODEL_NAMES, PROMPTS_DIR, RESULTS_DIR, SEED, SPLITTED_DIR
from homework4.hf import generate_responses, load_model
from homework4.programs import execute_code, strip_reasoning
from homework4.runtime import enable_determinism, setup_logging

logger = logging.getLogger(__name__)

# tools-think reasons inside <think>...</think> (up to 1024 tokens) before the program.
MAX_NEW_TOKENS = {"zero-shot": 32, "few-shot": 32, "tools": 512, "tools-think": 1536}
CODE_PROMPTING_METHODS = {"tools", "tools-think"}
REASONING_METHODS = {"tools-think"}
SPLITS = ("train", "validation", "test")


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the evaluation script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Answer every problem of the chosen splits with one model and every "
            "prompting method, then write one folder of CSV files per prompting "
            "method."
        )
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_NAMES),
        required=True,
        help="Short name of the model, also used in the output folder names.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SPLITTED_DIR,
        help="Directory with one {split}.parquet file per split.",
    )
    parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=PROMPTS_DIR,
        help="Directory with one system prompt file {method}.txt per method.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR / "prompting",
        help="Directory that receives one {method}_{model} folder per method.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(MAX_NEW_TOKENS),
        default=list(MAX_NEW_TOKENS),
        help="Prompting methods to evaluate.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=SPLITS,
        default=["train", "validation"],
        help="Splits to answer; test writes submission.csv and test.csv.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Answer only the first N problems of each split, for a smoke test.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of prompts generated together.",
    )
    parser.add_argument(
        "--log-every-batches",
        type=int,
        default=20,
        help="Log generation progress every N batches.",
    )
    parser.add_argument(
        "--adapter",
        default=None,
        help=(
            "LoRA adapter merged into the model before generation: a local "
            "directory or a Hugging Face repo id such as draklowell/USM-SLM-Gemma."
        ),
    )
    parser.add_argument(
        "--execution-timeout",
        type=int,
        default=5,
        help="Seconds one generated program may run before it counts as failed.",
    )
    return parser.parse_args()


def build_predictions(
    method: str, problems: pl.DataFrame, responses: list[str], timeout: int
) -> pl.DataFrame:
    """Turn the responses of one prompting method into predicted answers.

    Responses of a code prompting method are executed, after removing the
    reasoning of a reasoning method; the others are stripped of surrounding
    whitespace and taken as the answer. The raw response is kept either way.

    Args:
        method: Name of the prompting method.
        problems: Problems with an `id` column, in the order of `responses`.
        responses: Raw model responses.
        timeout: Seconds one generated program may run.

    Returns:
        Columns id, prediction, error and response.
    """
    if method in CODE_PROMPTING_METHODS:
        programs = (
            [strip_reasoning(response) for response in responses]
            if method in REASONING_METHODS
            else responses
        )
        executions = [execute_code(program, timeout) for program in programs]
    else:
        executions = [(response.strip(), None) for response in responses]
    return problems.select("id").with_columns(
        pl.Series("prediction", [answer for answer, _ in executions], pl.String),
        pl.Series("error", [error for _, error in executions], pl.String),
        pl.Series("response", responses, pl.String),
    )


def write_predictions(
    split_name: str,
    problems: pl.DataFrame,
    predictions: pl.DataFrame,
    output_dir: Path,
) -> None:
    """Write the predictions of one split and log the accuracy of labelled splits.

    A split without an `answer` column is written twice: as a submission with
    columns id and answer, and as test.csv with the predictions, execution errors
    and raw responses. A labelled split keeps the true answer next to the
    prediction, the execution error and the raw response.

    Args:
        split_name: Name of the split.
        problems: Problems of the split, with an `answer` column when labelled.
        predictions: Columns id, prediction, error and response.
        output_dir: Folder of the prompting method.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if "answer" not in problems.columns:
        submission_path = output_dir / "submission.csv"
        predictions.select("id", pl.col("prediction").alias("answer")).write_csv(
            submission_path
        )
        responses_path = output_dir / f"{split_name}.csv"
        predictions.write_csv(responses_path)
        logger.info(
            "Saved %d rows to %s and %s, %d errors",
            predictions.height,
            submission_path,
            responses_path,
            predictions["error"].is_not_null().sum(),
        )
        return
    output_path = output_dir / f"{split_name}.csv"
    evaluated = problems.select("id", "answer").join(
        predictions, on="id", how="left", validate="1:1", maintain_order="left"
    )
    evaluated.write_csv(output_path)
    accuracy = evaluated.select(
        pl.col("prediction")
        .eq(pl.col("answer").str.replace_all(",", ".", literal=True))
        .fill_null(False)
        .mean()
    ).item()
    logger.info(
        "Saved %d rows to %s, accuracy %.4f, %d errors",
        evaluated.height,
        output_path,
        accuracy,
        evaluated["error"].is_not_null().sum(),
    )


def main() -> None:
    """Answer every chosen split with one model and every chosen prompting method."""
    setup_logging()
    arguments = parse_arguments()
    enable_determinism(SEED)

    splits = {
        split_name: pl.read_parquet(arguments.data_dir / f"{split_name}.parquet")[
            : arguments.limit
        ]
        for split_name in arguments.splits
    }
    system_prompts = {
        method: (arguments.prompts_dir / f"{method}.txt").read_text()
        for method in arguments.methods
    }
    logger.info(
        "Problems per split %s",
        {split_name: problems.height for split_name, problems in splits.items()},
    )
    model, tokenizer = load_model(MODEL_NAMES[arguments.model], arguments.adapter)

    for method, system_prompt in system_prompts.items():
        for split_name, problems in splits.items():
            logger.info(
                "Running %s with %s on %d %s problems",
                method,
                arguments.model,
                problems.height,
                split_name,
            )
            responses = generate_responses(
                model,
                tokenizer,
                system_prompt,
                problems["statement"].to_list(),
                MAX_NEW_TOKENS[method],
                arguments.batch_size,
                arguments.log_every_batches,
            )
            write_predictions(
                split_name,
                problems,
                build_predictions(
                    method, problems, responses, arguments.execution_timeout
                ),
                arguments.output_dir / f"{method}_{arguments.model}",
            )


if __name__ == "__main__":
    main()
