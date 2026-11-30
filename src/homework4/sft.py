"""LoRA supervised fine-tuning of Gemma 3 4B IT on the tools prompting method.

Trains on data/splitted/train.parquet, whose `response` column already holds the
full tools programs checked by homework4.prepare_data, so validation stays
unseen. The loss covers only the assistant turn. Training is seeded and runs
with deterministic CUDA kernels, eager attention and a seeded shuffle, so reruns
on the same GPU type and library versions give the same adapter.

Usage:
    uv run python -m homework4.sft --output-dir results/sft/lora-r16
    # Continue a trained adapter on reasoning-first responses (homework4.distill).
    uv run python -m homework4.sft --output-dir results/sft/lora-r16-synth-think \
        --data data/distilled/train.parquet --epochs 1 \
        --system-prompt prompts/tools-think.txt \
        --init-adapter results/sft/lora-r16-synth/adapter
"""

import argparse
import json
import logging
import math
import random
from pathlib import Path

import numpy as np
import polars as pl
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Gemma3ForConditionalGeneration,
    GemmaTokenizer,
    get_cosine_schedule_with_warmup,
)

from homework4.chat import problem_messages, render_prompt
from homework4.config import MODEL_NAMES, PROMPTS_DIR, SEED, SPLITTED_DIR
from homework4.runtime import enable_determinism, setup_logging

logger = logging.getLogger(__name__)

MODEL_NAME = MODEL_NAMES["gemma"]
LORA_TARGET_MODULES = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
)
IGNORE_INDEX = -100


def parse_arguments() -> argparse.Namespace:
    """Parse the command line arguments of the fine-tuning script.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train a LoRA adapter on the tools programs of the train split."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=SPLITTED_DIR / "train.parquet",
        help="Parquet file with statement and response (full program) columns.",
    )
    parser.add_argument("--system-prompt", type=Path, default=PROMPTS_DIR / "tools.txt")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--limit", type=int, default=None, help="Use the first N examples."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help=(
            "Continue training this LoRA adapter instead of a new one; its rank, "
            "alpha, dropout and target modules replace the --lora-* options."
        ),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--log-every-steps", type=int, default=10)
    return parser.parse_args()


def enable_training_determinism(seed: int) -> None:
    """Seed every random number generator and force deterministic CUDA kernels.

    Args:
        seed: Seed for Python, NumPy and torch.
    """
    enable_determinism(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def tokenize_example(
    tokenizer: GemmaTokenizer, system_prompt: str, statement: str, completion: str
) -> tuple[list[int], list[int]]:
    """Tokenize one chat and mask everything before the assistant turn.

    The prompt is rendered exactly as homework4.evaluate renders it at inference,
    so the model learns to continue that prompt.

    Args:
        tokenizer: Gemma tokenizer.
        system_prompt: tools.txt system prompt.
        statement: Problem statement, the user message.
        completion: Target program, the assistant message.

    Returns:
        Input ids and labels, where prompt tokens are IGNORE_INDEX.
    """
    prompt = render_prompt(tokenizer, system_prompt, statement)
    full = tokenizer.apply_chat_template(
        [
            *problem_messages(system_prompt, statement),
            {"role": "assistant", "content": completion},
        ],
        tokenize=False,
    )
    if not full.startswith(prompt):
        raise ValueError("The chat template does not extend the generation prompt")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(full[len(prompt) :], add_special_tokens=False)[
        "input_ids"
    ]
    return (
        prompt_ids + completion_ids,
        [IGNORE_INDEX] * len(prompt_ids) + completion_ids,
    )


def collate(
    examples: list[tuple[list[int], list[int]]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    """Pad a batch on the right.

    Args:
        examples: Input ids and labels of each example.
        pad_token_id: Id of the padding token.

    Returns:
        input_ids, attention_mask, token_type_ids and labels tensors.
    """
    length = max(len(input_ids) for input_ids, _ in examples)
    input_ids = torch.full((len(examples), length), pad_token_id, dtype=torch.long)
    labels = torch.full((len(examples), length), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((len(examples), length), dtype=torch.long)
    for index, (example_ids, example_labels) in enumerate(examples):
        input_ids[index, : len(example_ids)] = torch.tensor(example_ids)
        labels[index, : len(example_labels)] = torch.tensor(example_labels)
        attention_mask[index, : len(example_ids)] = 1
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "token_type_ids": torch.zeros_like(input_ids),
        "labels": labels,
    }


def completion_loss(model, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mean cross entropy over completion tokens, projecting only their states.

    The full forward pass would build float logits for every prompt position over
    the 262k token vocabulary, about 6 GB per batch, although the loss uses only
    the few completion positions. Here the decoder runs once and the language
    model head is applied to the hidden states that predict a completion token.

    Args:
        model: PEFT wrapped Gemma3ForConditionalGeneration.
        batch: input_ids, attention_mask, token_type_ids and labels on the GPU.

    Returns:
        Scalar loss, averaged over the completion tokens of the batch.
    """
    base_model = model.get_base_model()
    hidden_states = base_model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        token_type_ids=batch["token_type_ids"],
        use_cache=False,
    ).last_hidden_state
    targets = batch["labels"][:, 1:]
    predicting = targets != IGNORE_INDEX
    logits = base_model.lm_head(hidden_states[:, :-1][predicting]).float()
    softcap = base_model.config.get_text_config().final_logit_softcapping
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return torch.nn.functional.cross_entropy(logits, targets[predicting])


def main() -> None:
    """Tokenize the training programs, train the LoRA adapter and save it with its
    metrics."""
    setup_logging()
    arguments = parse_arguments()
    enable_training_determinism(arguments.seed)
    arguments.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = pl.read_parquet(arguments.data).select("statement", "response")[
        : arguments.limit
    ]
    system_prompt = arguments.system_prompt.read_text()

    tokenizer = GemmaTokenizer.from_pretrained(MODEL_NAME)
    examples = [
        tokenize_example(tokenizer, system_prompt, statement, completion)
        for statement, completion in zip(dataset["statement"], dataset["response"])
    ]
    lengths = [len(input_ids) for input_ids, _ in examples]
    logger.info(
        "Tokenized %d examples from %s, length min %d, mean %.0f, max %d",
        len(examples),
        arguments.data,
        min(lengths),
        sum(lengths) / len(lengths),
        max(lengths),
    )

    logger.info("Loading %s on %s", MODEL_NAME, torch.cuda.get_device_name())
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    torch.manual_seed(arguments.seed)
    if arguments.init_adapter is not None:
        logger.info("Continuing training of adapter %s", arguments.init_adapter)
        model = PeftModel.from_pretrained(
            model, arguments.init_adapter, is_trainable=True
        )
        lora_config = model.peft_config["default"]
        logger.info(
            "Adapter rank %d, alpha %d, dropout %.2f",
            lora_config.r,
            lora_config.lora_alpha,
            lora_config.lora_dropout,
        )
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=arguments.lora_rank,
                lora_alpha=arguments.lora_alpha,
                lora_dropout=arguments.lora_dropout,
                target_modules=LORA_TARGET_MODULES,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    trainable, total = model.get_nb_trainable_parameters()
    logger.info(
        "Trainable parameters %d of %d (%.3f%%)",
        trainable,
        total,
        100 * trainable / total,
    )

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    steps_per_epoch = math.ceil(len(examples) / arguments.batch_size)
    total_steps = steps_per_epoch * arguments.epochs
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
        foreach=False,
        fused=False,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(arguments.warmup_ratio * total_steps), total_steps
    )
    shuffle_generator = torch.Generator().manual_seed(arguments.seed)

    history = []
    step = 0
    model.train()
    for epoch in range(1, arguments.epochs + 1):
        order = torch.randperm(len(examples), generator=shuffle_generator).tolist()
        running_loss = 0.0
        running_steps = 0
        for batch_start in range(0, len(order), arguments.batch_size):
            batch = collate(
                [
                    examples[index]
                    for index in order[batch_start : batch_start + arguments.batch_size]
                ],
                tokenizer.pad_token_id,
            )
            batch = {name: tensor.to(model.device) for name, tensor in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = completion_loss(model, batch)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters, arguments.max_grad_norm
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            running_loss += loss.item()
            running_steps += 1
            if step % arguments.log_every_steps == 0 or step == total_steps:
                record = {
                    "step": step,
                    "epoch": epoch,
                    "loss": running_loss / running_steps,
                    "gradient_norm": gradient_norm.item(),
                    "learning_rate": scheduler.get_last_lr()[0],
                }
                history.append(record)
                logger.info(
                    "Step %d/%d epoch %d loss %.4f grad norm %.3f lr %.2e",
                    step,
                    total_steps,
                    epoch,
                    record["loss"],
                    record["gradient_norm"],
                    record["learning_rate"],
                )
                running_loss = 0.0
                running_steps = 0

    model.save_pretrained(arguments.output_dir / "adapter")
    tokenizer.save_pretrained(arguments.output_dir / "adapter")
    (arguments.output_dir / "training.json").write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "examples": len(examples),
                "arguments": {
                    name: str(value) if isinstance(value, Path) else value
                    for name, value in vars(arguments).items()
                },
                "history": history,
            },
            indent=2,
        )
    )
    logger.info("Saved adapter and metrics to %s", arguments.output_dir)


if __name__ == "__main__":
    main()
