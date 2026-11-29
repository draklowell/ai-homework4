"""Write the cleaned train and validation splits with full tools programs as labels.

The split itself is fixed: the ids and row order of data/splitted/{split}.parquet
are kept. Each label from data/labeled/train.parquet (bare DeepSeek solutions that
report with `print`) becomes the full program the tools prompt asks for, with a
variables header and `decimal(` or `fraction(` instead of `print(` (see
homework4.programs.build_program). Every program must reproduce the true answer
in the evaluation sandbox, otherwise nothing is written. The labels are always
read from data/labeled, so rerunning gives the same files. test.parquet is left
as is.

Usage:
    uv run python -m homework4.prepare_data
"""

import argparse
import logging
from pathlib import Path

import polars as pl

from homework4.config import LABELED_PATH, SPLITTED_DIR
from homework4.programs import build_program, execute_code
from homework4.runtime import setup_logging

logger = logging.getLogger(__name__)

LABELED_SPLITS = ("train", "validation")
KEPT_COLUMNS = ("id", "skill", "skill_title", "statement", "answer")


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the data preparation script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Rewrite the labelled splits with full tools programs as labels."
    )
    parser.add_argument("--labels", type=Path, default=LABELED_PATH)
    parser.add_argument("--data-dir", type=Path, default=SPLITTED_DIR)
    parser.add_argument("--execution-timeout", type=int, default=5)
    return parser.parse_args()


def build_split(
    problems: pl.DataFrame, labels: pl.DataFrame, timeout: int
) -> pl.DataFrame:
    """Attach the full program of every problem and check it by execution.

    Args:
        problems: Problems of one split.
        labels: Columns id and response with the bare labelled solutions.
        timeout: Seconds one program may run.

    Returns:
        The kept columns and response, the full program, in the order of `problems`.

    Raises:
        ValueError: A program does not reproduce the true answer.
    """
    split = (
        problems.select(KEPT_COLUMNS)
        .join(labels, on="id", how="left", validate="1:1", maintain_order="left")
        .with_columns(
            pl.struct("statement", "response")
            .map_elements(
                lambda row: build_program(row["statement"], row["response"]),
                return_dtype=pl.String,
            )
            .alias("response")
        )
    )
    failures = []
    for row in split.iter_rows(named=True):
        prediction, error = execute_code(row["response"], timeout)
        if prediction != row["answer"]:
            failures.append((row["id"], row["answer"], prediction, error))
    if failures:
        raise ValueError(f"{len(failures)} built programs are wrong: {failures[:10]}")
    return split


def main() -> None:
    """Build, check and write every labelled split."""
    setup_logging()
    arguments = parse_arguments()
    labels = pl.read_parquet(arguments.labels).select("id", "response")
    splits = {
        split_name: build_split(
            pl.read_parquet(arguments.data_dir / f"{split_name}.parquet"),
            labels,
            arguments.execution_timeout,
        )
        for split_name in LABELED_SPLITS
    }
    for split_name, split in splits.items():
        path = arguments.data_dir / f"{split_name}.parquet"
        split.write_parquet(path)
        logger.info("Built, verified and saved %d programs to %s", split.height, path)


if __name__ == "__main__":
    main()
