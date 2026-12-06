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

    # Experiment 3: continue the synthetic adapter on Qwen reasoning traces
    # (homework4.distill), evaluated with the tools-think prompting method.
    modal run --detach -m homework4.modal_app::sft --run-name lora-r16-synth-think \
        --data data/distilled/train.parquet --epochs 1 \
        --system-prompt prompts/tools-think.txt \
        --init-adapter /results/sft/lora-r16-synth/adapter --eval-method tools-think
    modal volume get homework4-results sft/lora-r16-synth-think results/sft/

    # Final submission without training: the published adapter on an A10.
    modal run -m homework4.modal_app::predict
    modal volume get homework4-results predict results/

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
# Reasoning teacher of homework4.distill: Qwen3.8-27B in FP8 under vLLM on one H100.
TEACHER_GPU = "H100"
TEACHER_TIMEOUT_SECONDS = 2 * 60 * 60
TEACHER_MODEL = "Qwen/Qwen3.8-27B-FP8"
SYNTHETIC_SUBDIR = "data/synthethic"
DISTILLED_SUBDIR = "data/distilled"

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
# The synthetic train set of homework4.synthesize and the reasoning train set of
# homework4.distill are optional: without them locally the image is exactly as before.
for optional_subdir in (SYNTHETIC_SUBDIR, DISTILLED_SUBDIR):
    if (PROJECT_DIR / optional_subdir).is_dir():
        image = image.add_local_dir(
            PROJECT_DIR / optional_subdir,
            f"{REMOTE_PROJECT_DIR}/{optional_subdir}",
            ignore=["*.jsonl"],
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


# vLLM pins its own torch and transformers, so the teacher gets a separate image
# without the project code; it needs only the model and the Hugging Face cache.
teacher_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.34.0")
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "PYTHONUNBUFFERED": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
)


@app.cls(
    image=teacher_image,
    gpu=TEACHER_GPU,
    timeout=TEACHER_TIMEOUT_SECONDS,
    secrets=[hf_secret],
    volumes={HF_CACHE_DIR: hf_cache_volume},
    max_containers=1,
    scaledown_window=120,
)
class ReasoningTeacher:
    """A Qwen thinking model under vLLM that answers batches of problems.

    One container is kept warm between the chunks that homework4.distill sends,
    so the model loads once per run.
    """

    model: str = modal.parameter(default=TEACHER_MODEL)

    @modal.enter()
    def load(self) -> None:
        """Load the model into vLLM and keep its weights in the cache Volume."""
        from vllm import LLM

        self.llm = LLM(
            model=self.model,
            max_model_len=8192,
            gpu_memory_utilization=0.92,
            # Qwen3.8 has linear attention layers that need one state block per
            # running sequence; vLLM's default of 1024 exceeds the blocks of one
            # H100 and fails at startup.
            max_num_seqs=256,
            enable_prefix_caching=True,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        self.tokenizer = self.llm.get_tokenizer()
        hf_cache_volume.commit()

    @modal.method()
    def generate(
        self,
        system_prompt: str,
        rows: list[dict[str, str]],
        max_tokens: int,
        reasoning_effort: str,
        seed: int,
    ) -> list[dict]:
        """Answer every problem with reasoning and a program.

        The chat template opens the assistant turn with <think>, so the generated
        text is the reasoning, </think> and the final answer.

        Args:
            system_prompt: tools.txt system prompt.
            rows: Problems with `id` and `statement`.
            max_tokens: Most generated tokens per problem, reasoning included.
            reasoning_effort: low, medium or xhigh, passed to the chat template.
            seed: Sampling seed of every request.

        Returns:
            One record per row with id, reasoning, content, finish_reason and
            usage (prompt, completion and reasoning tokens).
        """
        from vllm import SamplingParams

        # Sampling parameters recommended by the model card for thinking mode.
        sampling = SamplingParams(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            max_tokens=max_tokens,
            seed=seed,
        )
        conversations = [
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": row["statement"]},
            ]
            for row in rows
        ]
        outputs = self.llm.chat(
            conversations,
            sampling,
            chat_template_kwargs={"reasoning_effort": reasoning_effort},
            use_tqdm=False,
        )
        records = []
        for row, output in zip(rows, outputs, strict=True):
            completion = output.outputs[0]
            text = completion.text.removeprefix("<think>")
            reasoning, closed, content = text.partition("</think>")
            records.append(
                {
                    "id": row["id"],
                    "reasoning": reasoning.strip(),
                    "content": content.strip() if closed else "",
                    "finish_reason": completion.finish_reason,
                    "usage": {
                        "prompt_tokens": len(output.prompt_token_ids),
                        "completion_tokens": len(completion.token_ids),
                        "completion_tokens_details": {
                            "reasoning_tokens": len(
                                self.tokenizer.encode(
                                    reasoning, add_special_tokens=False
                                )
                            )
                        },
                    },
                }
            )
        return records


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
def train(
    run_name: str,
    arguments: list[str],
    eval_splits: list[str],
    eval_method: str = "tools",
) -> str | None:
    """Run homework4.sft and spawn the evaluation of the trained adapter.

    The evaluation is spawned from here rather than from the local entrypoint, so
    it still starts when the run is detached.

    Args:
        run_name: Folder under sft/ in the results Volume.
        arguments: Further command line arguments of homework4.sft.
        eval_splits: Splits the adapter is evaluated on; no evaluation when empty.
        eval_method: Prompting method of the evaluation, such as tools or
            tools-think.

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
            eval_method,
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
    system_prompt: str = "",
    init_adapter: str = "",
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
        system_prompt: System prompt file relative to the project directory; the
            default of homework4.sft when empty.
        init_adapter: Adapter directory to continue training, such as
            /results/sft/lora-r16-synth/adapter in the results Volume; a new
            adapter when empty.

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
    if system_prompt:
        arguments += ["--system-prompt", system_prompt]
    if init_adapter:
        arguments += ["--init-adapter", init_adapter]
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
    system_prompt: str = "",
    init_adapter: str = "",
    eval_method: str = "tools",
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
        system_prompt: System prompt file relative to the project directory, such
            as prompts/tools-think.txt; prompts/tools.txt when empty.
        init_adapter: Adapter directory in the results Volume to continue
            training, such as /results/sft/lora-r16-synth/adapter.
        eval_method: Prompting method of the evaluation; must match the system
            prompt the adapter was trained with.
    """
    arguments = sft_arguments(
        epochs,
        batch_size,
        learning_rate,
        lora_rank,
        lora_alpha,
        seed,
        limit,
        data,
        system_prompt,
        init_adapter,
    )
    evaluation_id = train.remote(
        run_name, arguments, eval_splits.split(",") if eval_splits else [], eval_method
    )
    print(f"Finished training; outputs in homework4-results:/sft/{run_name}")
    if evaluation_id is not None:
        modal.FunctionCall.from_id(evaluation_id).get()
        print(f"Finished evaluation; results in homework4-results:/sft/{run_name}")


@app.local_entrypoint()
def predict(
    adapter: str = "draklowell/USM-SLM-Gemma",
    method: str = "tools-think",
    splits: str = "validation,test",
    output_subdir: str = "predict",
) -> None:
    """Answer the chosen splits with a trained adapter, without training.

    With the defaults this repeats the evaluation of the final submission: the
    published lora-r16-synth-think adapter, the tools-think prompting method, and
    validation before test in one A10 container, as in the sft entrypoint.

    Args:
        adapter: Hugging Face repo id of the adapter, or its directory in the
            results Volume, such as /results/sft/lora-r16-synth-think/adapter.
        method: Prompting method the adapter was trained with.
        splits: Comma separated splits; test writes submission.csv.
        output_subdir: Folder in the results Volume that receives the outputs.
    """
    evaluate.remote(
        "gemma",
        output_subdir,
        ["--methods", method, "--splits", *splits.split(","), "--adapter", adapter],
    )
    print(f"Finished; results in homework4-results:/{output_subdir}/{method}_gemma")
