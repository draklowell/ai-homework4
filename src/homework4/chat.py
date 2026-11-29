"""Chat prompts, rendered identically at training and at inference."""

from transformers import PreTrainedTokenizerBase


def problem_messages(system_prompt: str, statement: str) -> list[dict[str, str]]:
    """Build the chat that asks a model to answer one problem.

    Args:
        system_prompt: System prompt of the prompting method.
        statement: Problem statement, sent as the user message.

    Returns:
        System and user messages.
    """
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": statement},
    ]


def render_prompt(
    tokenizer: PreTrainedTokenizerBase, system_prompt: str, statement: str
) -> str:
    """Render the chat of one problem up to the start of the assistant turn.

    Args:
        tokenizer: Tokenizer with the chat template of the model.
        system_prompt: System prompt of the prompting method.
        statement: Problem statement, sent as the user message.

    Returns:
        The prompt text, without tokenization.
    """
    return tokenizer.apply_chat_template(
        problem_messages(system_prompt, statement),
        tokenize=False,
        add_generation_prompt=True,
    )
