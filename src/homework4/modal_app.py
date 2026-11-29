"""Run evaluation and fine-tuning on Modal GPUs.

Usage:
    # Experiment 1: prompting strategies, one A10 container per model.
    modal run -m homework4.modal_app::prompting --models gemma,mamay
    modal run -m homework4.modal_app::prompting --models gemma --methods tools --limit 8
    modal volume get homework4-results prompting results/

    # Experiment 2: SFT on an L40S, then evaluation of the adapter on an A10.
    modal run --detach -m homework4.modal_app::sft --run-name lora-r16
    modal volume get homework4-results sft/lora-r16 results/sft/

    # Experiment 2 on the template-balanced synthetic train set (homework4.synthesize).
    modal run --detach -m homework4.modal_app::sft --run-name lora-r16-synth \
        --data data/synthethic/train.parquet --epochs 1
    modal volume get homework4-results sft/lora-r16-synth results/sft/

Outputs go to the `homework4-results` Volume, mirroring the local results/ folder.
The GPU types and every library version are pinned, because deterministic runs
reproduce bit for bit only on the same hardware and software. The Hugging Face
token is read from the local `hf auth` token file, because google/gemma-3-4b-it
is gated. The scripts run as subprocesses, because the execution timeout of
generated code uses SIGALRM, which needs the main thread of a process.
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

PROJECT_DIR = Path(__file__).resolve().parents[2]
REMOTE_PROJECT_DIR = "/root/project"
RESULTS_DIR = "/results"
HF_CACHE_DIR = "/hf-cache"
EVALUATION_GPU = "A10"
TRAINING_GPU = "L40S"
EVALUATION_TIMEOUT_SECONDS = 10 * 60 * 60
TRAINING_TIMEOUT_SECONDS = 6 * 60 * 60
SYNTHETIC_SUBDIR = "data/synthethic"

app = modal.App("homework4")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch==2.14.1",
        "transformers==5.24.1",
        "peft==0.22.0",
        "accelerate==1.16.0",
        "numpy",
        "polars==2.2.0",
        "sentencepiece",
        "protobuf",
    )
    .env({"HF_HOME": HF_CACHE_DIR, "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root"})
    .add_local_dir(PROJECT_DIR / "data/splitted", f"{REMOTE_PROJECT_DIR}/data/splitted")
    .add_local_dir(PROJECT_DIR / "prompts", f"{REMOTE_PROJECT_DIR}/prompts")
)
# The synthetic train set of homework4.synthesize is optional: without it locally the
# image is exactly as before.
if (PROJECT_DIR / SYNTHETIC_SUBDIR).is_dir():
    image = image.add_local_dir(
        PROJECT_DIR / SYNTHETIC_SUBDIR, f"{REMOTE_PROJECT_DIR}/{SYNTHETIC_SUBDIR}"
    )
image = image.add_local_python_source("homework4")

results_volume = modal.Volume.from_name("homework4-results", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("homework4-hf-cache", create_if_missing=True)

if modal.is_local():
    hf_token = (Path.home() / ".cache/huggingface/token").read_text().strip()
    hf_secret = modal.Secret.from_dict({"HF_TOKEN": hf_token})
else:
    hf_secret = modal.Secret.from_dict({})

FUNCTION_OPTIONS = {
    "image": image,
    "secrets": [hf_secret],
    "volumes": {RESULTS_DIR: results_volume, HF_CACHE_DIR: hf_cache_volume},
}


def run_module(module: str, arguments: list[str]) -> None:
    """Run a homework4 command line module in the project directory and commit
    the Volumes afterwards, also when it fails.

    Args:
        module: Module name under homework4, such as evaluate.
        arguments: Command line arguments of the module.
    """
    command = [sys.executable, "-m", f"homework4.{module}", *arguments]
    print("Running", " ".join(command), flush=True)
    try:
        subprocess.run(command, cwd=REMOTE_PROJECT_DIR, env=os.environ, check=True)
    finally:
        results_volume.commit()
        hf_cache_volume.commit()


@app.function(
    gpu=EVALUATION_GPU, timeout=EVALUATION_TIMEOUT_SECONDS, **FUNCTION_OPTIONS
)
def evaluate(model: str, output_subdir: str, arguments: list[str]) -> None:
    """Run homework4.evaluate for one model.

    Args:
        model: Short model name accepted by --model.
        output_subdir: Folder in the results Volume that receives the outputs.
        arguments: Further command line arguments of homework4.evaluate.
    """
    results_volume.reload()
    run_module(
        "evaluate",
        [
            "--model",
            model,
            "--output-dir",
            f"{RESULTS_DIR}/{output_subdir}",
            *arguments,
        ],
    )


@app.function(gpu=TRAINING_GPU, timeout=TRAINING_TIMEOUT_SECONDS, **FUNCTION_OPTIONS)
def train(run_name: str, arguments: list[str], eval_splits: list[str]) -> str | None:
    """Run homework4.sft and spawn the evaluation of the trained adapter.

    The evaluation is spawned from here rather than from the local entrypoint, so
    it still starts when the run is detached.

    Args:
        run_name: Folder under sft/ in the results Volume.
        arguments: Further command line arguments of homework4.sft.
        eval_splits: Splits the adapter is evaluated on; no evaluation when empty.

    Returns:
        Id of the spawned evaluation call, or None without evaluation.
    """
    output_subdir = f"sft/{run_name}"
    run_module("sft", ["--output-dir", f"{RESULTS_DIR}/{output_subdir}", *arguments])
    if not eval_splits:
        return None
    call = evaluate.spawn(
        "gemma",
        output_subdir,
        [
            "--methods",
            "tools",
            "--splits",
            *eval_splits,
            "--adapter",
            f"{RESULTS_DIR}/{output_subdir}/adapter",
        ],
    )
    return call.object_id


@app.local_entrypoint()
def prompting(
    models: str = "gemma,mamay",
    output_subdir: str = "prompting",
    limit: int = 0,
    methods: str = "",
    splits: str = "",
) -> None:
    """Experiment 1: evaluate prompting methods, one GPU container per model.

    Args:
        models: Comma separated short model names.
        output_subdir: Folder in the results Volume that receives the outputs.
        limit: Answer only the first N problems of each split when positive.
        methods: Comma separated prompting methods; all methods when empty.
        splits: Comma separated splits; train and validation when empty.
    """
    arguments = ["--limit", str(limit)] if limit > 0 else []
    if methods:
        arguments += ["--methods", *methods.split(",")]
    if splits:
        arguments += ["--splits", *splits.split(",")]
    calls = {
        model: evaluate.spawn(model, output_subdir, arguments)
        for model in models.split(",")
    }
    for model, call in calls.items():
        call.get()
        print(f"Finished {model}; results in homework4-results:/{output_subdir}")


def sft_arguments(
    epochs: int,
    batch_size: int,
    learning_rate: float,
    lora_rank: int,
    lora_alpha: int,
    seed: int,
    limit: int = 0,
    data: str = "",
) -> list[str]:
    """Build the command line arguments of homework4.sft for the sft entrypoint.

    Args:
        epochs: Passes over the training examples.
        batch_size: Examples per optimizer step.
        learning_rate: Peak learning rate of the cosine schedule.
        lora_rank: LoRA rank.
        lora_alpha: LoRA scaling numerator.
        seed: Seed for initialisation, dropout and shuffling.
        limit: Train on the first N examples only when positive.
        data: Training parquet file relative to the project directory; the
            default of homework4.sft when empty.

    Returns:
        Arguments of homework4.sft, without --output-dir.
    """
    arguments = [
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate),
        "--lora-rank", str(lora_rank),
        "--lora-alpha", str(lora_alpha),
        "--seed", str(seed),
    ]  # fmt: skip
    if limit > 0:
        arguments += ["--limit", str(limit)]
    if data:
        arguments += ["--data", data]
    return arguments


@app.local_entrypoint()
def sft(
    run_name: str = "lora-r16",
    limit: int = 0,
    epochs: int = 2,
    batch_size: int = 4,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    seed: int = 2026,
    eval_splits: str = "validation,test",
    data: str = "",
) -> None:
    """Experiment 2: train a LoRA adapter on the train split, then evaluate it.

    Args:
        run_name: Folder under sft/ in the results Volume.
        limit: Train on the first N examples only when positive.
        epochs: Passes over the training examples.
        batch_size: Examples per optimizer step.
        learning_rate: Peak learning rate of the cosine schedule.
        lora_rank: LoRA rank.
        lora_alpha: LoRA scaling numerator.
        seed: Seed for initialisation, dropout and shuffling.
        eval_splits: Comma separated splits for the evaluation of the adapter;
            no evaluation when empty.
        data: Training parquet file relative to the project directory, such as
            data/synthethic/train.parquet; data/splitted/train.parquet when empty.
    """
    arguments = sft_arguments(
        epochs, batch_size, learning_rate, lora_rank, lora_alpha, seed, limit, data
    )
    evaluation_id = train.remote(
        run_name, arguments, eval_splits.split(",") if eval_splits else []
    )
    print(f"Finished training; outputs in homework4-results:/sft/{run_name}")
    if evaluation_id is not None:
        modal.FunctionCall.from_id(evaluation_id).get()
        print(f"Finished evaluation; results in homework4-results:/sft/{run_name}")
