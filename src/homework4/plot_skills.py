"""Plot accuracy per skill of every prompting method as a heatmap.

Reads the predictions written by homework4.evaluate for the train and validation
splits (results/prompting/{method}_{model}/{split}.csv), pools both splits, since
prompting trains nothing, and writes one heatmap with a row per skill, sorted by
mean accuracy, and a column per model and method. Accuracy is the share of
predictions equal to the answer with the decimal comma replaced by a dot, the
same comparison as homework4.evaluate.

Usage:
    uv run --with matplotlib python -m homework4.plot_skills
"""

import argparse
from pathlib import Path

import polars as pl

from homework4.config import RESULTS_DIR, SPLITTED_DIR

MODELS = {"gemma": "Gemma 3 4B", "mamay": "MamayLM"}
METHODS = {"zero-shot": "Zero-shot", "few-shot": "Few-shot", "tools": "Tool use"}
SPLITS = ("train", "validation")
SKILL_NAMES = {
    "AVG": "Arithmetic mean",
    "D-ADD": "Decimal addition",
    "D-MUL10": "Decimals × / ÷ 10, 100, 1000",
    "D-SUB": "Decimal subtraction",
    "EQ-ADD-SUB": "Equations: + and −",
    "EQ-MUL": "Equations: × and ÷",
    "F-MIXED": "Improper fractions, mixed numbers",
    "F-REDUCE": "Reducing fractions",
    "G-AREA": "Area of rectangle / square",
    "G-PERIM": "Perimeter of rectangle / square",
    "G-VOL": "Volume of cuboid",
    "MOTION": "Motion problems",
    "N-ADD-MULTI": "Multi-digit addition",
    "N-DIV-MULTI": "Multi-digit division",
    "N-DIVREM": "Division with remainder",
    "N-DIVTEST": "Divisibility tests",
    "N-GCD": "Greatest common divisor",
    "N-LCM": "Least common multiple",
    "N-MUL-MULTI": "Multi-digit multiplication",
    "N-ORDER": "Order of operations",
    "N-POWER": "Powers",
    "N-ROUND": "Rounding",
    "N-SUB-MULTI": "Multi-digit subtraction",
    "P-PCT": "Percentages",
    "U-LEN": "Units of length",
    "U-MASS": "Units of mass",
    "U-TIME": "Units of time",
    "WORD-1": "One-step word problems",
    "WORD-2": "Two-step word problems",
}
# Sequential blue ramp, light (near zero) to dark (high accuracy).
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT_INK = "#1f1f1f"


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the plotting script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Plot accuracy per skill of every prompting method."
    )
    parser.add_argument("--data-dir", type=Path, default=SPLITTED_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "prompting")
    parser.add_argument(
        "--output", type=Path, default=Path("images/skill-accuracy-prompting.png")
    )
    return parser.parse_args()


def load_correctness(data_dir: Path, results_dir: Path) -> pl.DataFrame:
    """Mark every pooled train and validation prediction as correct or not.

    Args:
        data_dir: Directory with {split}.parquet holding id and skill.
        results_dir: Directory with one {method}_{model} folder per method.

    Returns:
        Columns skill, column (model and method key) and correct.
    """
    skills = pl.concat(
        pl.read_parquet(data_dir / f"{split}.parquet").select("id", "skill")
        for split in SPLITS
    )
    frames = []
    for model in MODELS:
        for method in METHODS:
            predictions = pl.concat(
                pl.read_csv(
                    results_dir / f"{method}_{model}" / f"{split}.csv",
                    infer_schema=False,
                ).select("id", "answer", "prediction")
                for split in SPLITS
            )
            frames.append(
                predictions.join(skills, on="id", how="inner", validate="1:1").select(
                    "skill",
                    pl.lit(f"{model}/{method}").alias("column"),
                    pl.col("prediction")
                    .eq(pl.col("answer").str.replace_all(",", ".", literal=True))
                    .fill_null(False)
                    .alias("correct"),
                )
            )
    return pl.concat(frames)


def main() -> None:
    """Compute accuracy per skill and column, then draw and save the heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    arguments = parse_arguments()
    correctness = load_correctness(arguments.data_dir, arguments.results_dir)
    columns = [f"{model}/{method}" for model in MODELS for method in METHODS]

    per_skill = (
        correctness.group_by("skill", "column")
        .agg(pl.col("correct").mean().alias("accuracy"))
        .pivot("column", index="skill", values="accuracy")
        .select("skill", *columns)
    )
    per_skill = per_skill.with_columns(pl.mean_horizontal(columns).alias("mean")).sort(
        "mean", descending=True
    )
    overall = correctness.group_by("column").agg(pl.col("correct").mean())
    overall_by_column = dict(overall.iter_rows())
    problem_count = correctness.filter(pl.col("column") == columns[0]).height

    skill_matrix = per_skill.select(columns).to_numpy() * 100
    overall_row = [overall_by_column[column] * 100 for column in columns]
    colormap = LinearSegmentedColormap.from_list("blue", RAMP)
    colormap.set_bad("#ffffff")

    row_count = len(per_skill)
    figure, (skill_axis, overall_axis) = plt.subplots(
        2,
        1,
        figsize=(8.6, 0.27 * row_count + 2.2),
        gridspec_kw={"height_ratios": [row_count, 1.4], "hspace": 0.06},
    )
    # A blank column separates the two models.
    gap = [3]

    def with_gap(values):
        import numpy as np

        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[None, :]
        return np.insert(values, gap, np.nan, axis=1)

    skill_axis.imshow(
        with_gap(skill_matrix), cmap=colormap, vmin=0, vmax=100, aspect="auto"
    )
    overall_axis.imshow(
        with_gap(overall_row), cmap=colormap, vmin=0, vmax=100, aspect="auto"
    )

    x_positions = [0, 1, 2, 4, 5, 6]
    for axis in (skill_axis, overall_axis):
        for edge in axis.spines.values():
            edge.set_visible(False)
        axis.tick_params(which="both", length=0, colors=TEXT_INK, labelsize=9)
        axis.set_xticks([position - 0.5 for position in range(8)], minor=True)
        axis.grid(which="minor", axis="x", color="#ffffff", linewidth=2)
        axis.set_xticks([])

    skill_axis.set_yticks(range(row_count))
    skill_axis.set_yticklabels(
        [f"{SKILL_NAMES[skill]}  ({skill})" for skill in per_skill["skill"]]
    )
    skill_axis.set_yticks([row - 0.5 for row in range(row_count + 1)], minor=True)
    skill_axis.grid(which="minor", axis="y", color="#ffffff", linewidth=2)
    for row, values in enumerate(skill_matrix):
        for position, value in zip(x_positions, values):
            skill_axis.text(
                position,
                row,
                f"{value:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color="#ffffff" if value >= 45 else TEXT_INK,
            )

    skill_axis.xaxis.set_ticks_position("top")
    skill_axis.set_xticks(x_positions)
    skill_axis.set_xticklabels(list(METHODS.values()) * 2, fontsize=9)
    for center, model_name in zip((1, 5), MODELS.values()):
        skill_axis.text(
            center,
            -2.1,
            model_name,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=TEXT_INK,
        )

    overall_axis.set_yticks([0])
    overall_axis.set_yticklabels([f"All problems (n={problem_count})"])
    overall_axis.get_yticklabels()[0].set_fontweight("bold")
    for position, value in zip(x_positions, overall_row):
        overall_axis.text(
            position,
            0,
            f"{value:.0f}%",
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="#ffffff" if value >= 45 else TEXT_INK,
        )

    figure.suptitle(
        "Accuracy per skill of prompting, train + validation",
        x=0.02,
        ha="left",
        fontsize=11,
        color=TEXT_INK,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=200, bbox_inches="tight", facecolor="#ffffff")
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
