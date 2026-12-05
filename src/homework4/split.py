"""Split the labelled training problems into train and validation.

The split is stratified by skill, presence of steps and answer format (fraction,
decimal or integer): every stratum sends a rounded `--validation-fraction` of its
rows to validation. Inside a stratum rows are ordered by the blake2b digest of the
seed and their id, so the split does not depend on row order or the polars version.
Both splits keep the row order of the raw CSV. The raw test problems are copied
unchanged.

The labels of data/labeled/train.parquet (written by homework4.label) are attached
as the `response` column; every problem must have exactly one label. The labels do
not influence which rows go to validation. homework4.prepare_data then rewrites the
train and validation files with the kept columns and full tools programs as labels,
so run it again after this script.

Pipeline: homework4.label -> homework4.split -> homework4.prepare_data.

Usage:
    uv run python -m homework4.split
    uv run python -m homework4.prepare_data
"""

import argparse
import logging
from hashlib import blake2b
from pathlib import Path

import polars as pl

from homework4.config import LABELED_PATH, RAW_DIR, SEED, SPLITTED_DIR
from homework4.runtime import setup_logging

logger = logging.getLogger(__name__)

STRATA_COLUMNS = ["skill", "has_steps", "answer_format"]
TYPICAL_ERROR_DTYPE = pl.List(
    pl.Struct(
        [
            pl.Field("id", pl.String),
            pl.Field("value", pl.String),
            pl.Field("explanation", pl.String),
        ]
    )
)


def read_train_problems(path: Path) -> pl.DataFrame:
    """Read the raw training CSV with every column as a string and decode its lists.

    Answers stay strings, so formats such as `0,5` and `1/6` are kept as written.

    Args:
        path: Raw training CSV with columns id, skill, skill_title, statement, answer,
            steps, hints and typical_errors.

    Returns:
        The problems with `steps` and `hints` decoded into lists of strings and
        `typical_errors` into lists of structs with fields id, value and explanation.
    """
    return pl.read_csv(path, infer_schema=False).with_columns(
        pl.col("steps", "hints").str.json_decode(pl.List(pl.String)),
        pl.col("typical_errors").str.json_decode(TYPICAL_ERROR_DTYPE),
    )


def classify_answer_format(answer: pl.Expr) -> pl.Expr:
    """Classify each answer as a common fraction, a decimal or an integer.

    Args:
        answer: String expression with answers as written in the dataset.

    Returns:
        String expression with the values `fraction`, `decimal` or `integer`.
    """
    return (
        pl.when(answer.str.contains("/", literal=True))
        .then(pl.lit("fraction"))
        .when(answer.str.contains(r"[.,]"))
        .then(pl.lit("decimal"))
        .otherwise(pl.lit("integer"))
    )


def attach_labels(problems: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Join the generated solutions onto the raw problems by id.

    Fails with ValueError when a problem has no label or a label has no problem,
    because a split with silently dropped rows would not cover the training data.

    Args:
        problems: Raw training problems with an `id` column.
        labels: Generated solutions with columns id and response.

    Returns:
        The problems with an added `response` column.
    """
    unlabeled_count = problems.join(labels, on="id", how="anti").height
    unknown_count = labels.join(problems, on="id", how="anti").height
    if unlabeled_count or unknown_count:
        raise ValueError(
            f"{unlabeled_count} problems have no label and {unknown_count} labels "
            "have no problem"
        )
    return problems.join(labels, on="id", how="inner", validate="1:1")


def assign_validation_rows(
    problems: pl.DataFrame, validation_fraction: float, seed: int
) -> pl.Series:
    """Choose the validation rows stratified by skill, steps presence and answer format.

    Every stratum sends a rounded `validation_fraction` of its rows to validation.
    Rows are ordered inside each stratum by the blake2b digest of the seed and their
    id, so the split does not depend on row order or the polars version.

    Args:
        problems: Problems with columns id, skill, has_steps and answer_format.
        validation_fraction: Share of every stratum that goes to validation.
        seed: Seed mixed into the digest that orders the rows.

    Returns:
        Boolean series named `is_validation`, aligned with the rows of `problems`.
    """
    return problems.select(
        pl.col("id")
        .map_elements(
            lambda problem_id: blake2b(f"{seed}:{problem_id}".encode()).hexdigest(),
            return_dtype=pl.String,
        )
        .rank("ordinal")
        .over(STRATA_COLUMNS)
        .le(pl.len().over(STRATA_COLUMNS).mul(validation_fraction).round())
        .alias("is_validation")
    ).to_series()


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the split script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Attach generated solutions to the raw training problems and split them "
            "into train and validation, stratified by skill, presence of steps and "
            "answer format. The raw test problems are copied unchanged."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DIR / "train.csv",
        help="Raw training CSV from the competition.",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=LABELED_PATH,
        help="Parquet file with columns id and response written by homework4.label.",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=RAW_DIR / "test.csv",
        help="Raw test CSV from the competition, copied to test.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SPLITTED_DIR,
        help=(
            "Directory that receives train.parquet, validation.parquet and "
            "test.parquet."
        ),
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Share of every stratum that goes to the validation split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed that decides which rows of a stratum go to validation.",
    )
    return parser.parse_args()


def main() -> None:
    """Attach labels to the raw training data, write the stratified split and copy
    the test problems."""
    setup_logging()
    arguments = parse_arguments()
    problems = attach_labels(
        read_train_problems(arguments.input), pl.read_parquet(arguments.labels)
    ).with_columns(
        pl.col("steps").list.len().gt(0).alias("has_steps"),
        classify_answer_format(pl.col("answer")).alias("answer_format"),
    )
    problems = problems.with_columns(
        assign_validation_rows(problems, arguments.validation_fraction, arguments.seed)
    )

    strata = problems.group_by(STRATA_COLUMNS).agg(
        pl.len().alias("row_count"), pl.col("is_validation").sum()
    )
    logger.info(
        "%d strata of %d to %d rows, %d strata without validation rows",
        strata.height,
        strata["row_count"].min(),
        strata["row_count"].max(),
        strata.filter(pl.col("is_validation").eq(0)).height,
    )

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, is_validation in (("train", False), ("validation", True)):
        split = problems.filter(pl.col("is_validation").eq(is_validation)).drop(
            "has_steps", "is_validation"
        )
        split_path = arguments.output_dir / f"{split_name}.parquet"
        split.write_parquet(split_path)
        logger.info("Saved %d rows to %s", split.height, split_path)

    test_problems = pl.read_csv(arguments.test, infer_schema=False)
    test_path = arguments.output_dir / "test.parquet"
    test_problems.write_parquet(test_path)
    logger.info("Saved %d rows to %s", test_problems.height, test_path)


if __name__ == "__main__":
    main()
