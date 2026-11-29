"""Ukrainian school math problems answered by Gemma 3 4B models.

Experiments:
    1. Prompting strategies (`homework4.evaluate`): zero-shot, few-shot and tools
       prompts on the base models.
    2. SFT on DeepSeek V4.1 labels (`homework4.sft`, then `homework4.evaluate`
       with the adapter).

Data pipeline: `homework4.label` (OpenRouter) labels raw train problems,
`homework4.prepare_data` turns the labels into full tools programs in
data/splitted. `homework4.modal_app` runs evaluation and training on Modal GPUs.
"""
