"""Local Hugging Face inference on the first visible GPU."""

import logging
import math
from pathlib import Path

import torch
from transformers import Gemma3ForConditionalGeneration, GemmaTokenizer

from homework4.chat import render_prompt

logger = logging.getLogger(__name__)


def load_model(
    model_name: str, adapter: str | Path | None = None
) -> tuple[Gemma3ForConditionalGeneration, GemmaTokenizer]:
    """Load a model in bfloat16 on the GPU with a tokenizer that pads on the left.

    Args:
        model_name: Hugging Face model id.
        adapter: LoRA adapter merged into the model, if any: a local directory or
            a Hugging Face repo id such as draklowell/USM-SLM-Gemma.

    Returns:
        The model and its tokenizer.
    """
    logger.info("Loading %s on %s", model_name, torch.cuda.get_device_name())
    tokenizer = GemmaTokenizer.from_pretrained(model_name, padding_side="left")
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter is not None:
        from peft import PeftModel

        logger.info("Merging LoRA adapter %s", adapter)
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    return model, tokenizer


def generate_responses(
    model: Gemma3ForConditionalGeneration,
    tokenizer: GemmaTokenizer,
    system_prompt: str,
    statements: list[str],
    max_new_tokens: int,
    batch_size: int,
    log_every_batches: int,
) -> list[str]:
    """Generate one greedy response per problem statement in fixed size batches.

    Args:
        model: Model on the GPU.
        tokenizer: Tokenizer of the model, padding on the left.
        system_prompt: System prompt of the prompting method.
        statements: Problem statements, sent as user messages.
        max_new_tokens: Maximum number of generated tokens per response.
        batch_size: Number of prompts generated together.
        log_every_batches: Log progress every this many batches.

    Returns:
        The decoded responses in the order of `statements`.
    """
    responses = []
    batch_count = math.ceil(len(statements) / batch_size)
    for batch_number, batch_start in enumerate(
        range(0, len(statements), batch_size), start=1
    ):
        prompts = [
            render_prompt(tokenizer, system_prompt, statement)
            for statement in statements[batch_start : batch_start + batch_size]
        ]
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        responses.extend(
            tokenizer.batch_decode(
                output_ids[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
        )
        if batch_number % log_every_batches == 0 or batch_number == batch_count:
            logger.info("Generated batch %d of %d", batch_number, batch_count)
    return responses
