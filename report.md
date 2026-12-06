---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Andrii Kryvyi
course: Artificial Intelligence · UCU
date: 2026-12-05
---

## Data

The original dataset was split into training and test sets (1526 and 3561 respectively). The latter was used only for evaluation. The training set has a lot of additional columns, but for my homework I have only used `id`, `statement`, `answer`, `skill` and `steps` columns. `steps` column was used only for stratified splitting as a proxy for the complexity of the problem. Afterwards this column was not used.

I have split the training set into a training and validation sets with 80/20 ratio, stratified by `skill`, `len(steps) > 0` and answer format (`integer`, `decimal`, `fraction`). The splitting rule has used `blake2b` hash of the `<seed>:<id>` string, where `seed=2026` for reproducibility. The resulting training and validation sets have 1221 and 305 examples respectively. For both train and validation sets I have additionally created a `response` column with teacher's tool call, as described in [tool call distillation](#tool-call-distillation) section, formatted as described in [training objective](#training-objective) section.

For all experiments I have the following splits of the original dataset:
| Split | Size | Specific columns | Purpose |
|-------|------|------------------|---------|
| `train.parquet` | 1221 | `answer`, `response` | Training of the model |
| `validation.parquet` | 305 | `answer`, `response` | Prompt tuning and offline evaluation |
| `test.parquet` | 3561 | none | Online evaluation |

For `validation.parquet` the `response` column was not actually used.

## Tool call distillation

To train the model to produce correct tool calls, I have used the `DeepSeek v4.1 Flash` model as a teacher. Each `statement` was masked using [masking procedure](#masking-procedure).

After that masked rows were grouped sequentially into batches of 100 rows and sent to the teacher model with the [labeler prompt](#appendix-b-labeler-prompt) using OpenRouter API. The temperature was set to 0.0 to make the teacher deterministic.

Each teacher response was parsed and executed using [execution logic](#execution-logic) and the answer was compared to the original `answer` column.

The teacher with masking has correctly solved all 1526 problems.

## Synthetic data generation

Synthetic data was generated using only `train.parquet` data.

First I have grouped all the problems by the masked statement from [masking procedure](#masking-procedure). This group is called a "problem template", since each template requires the same reasoning steps and the same tool call (with different arguments). There were 208 unique problem templates in the training set, which were extremely imbalanced: 191 of templates had less than 16 actual problems.

The synthetic data was generated per problem template and only for templates with less than 16 problems. The number of synthetic problems per template was set such that the total number of problems per template (original + synthetic) was 16. Generation was limited to 200 trials per candidate row.

For each template:
1. Draw a new random values for arguments - `zN` and `dN` variables;
2. Check wether values satisfy the following constraints:
- Integers keep their sign, digit count and the Ukrainian noun-agreement class (1 / 2–4 / 5+).
- Each pair of integers keeps its order, divisibility and whether the two share a common factor.
- Divisibility and common factors are relaxed after 100 failed draws.
- Decimals keep the size of the whole-number part, the number of decimal places, the separator and whether the last digit is zero.
3. Execute the same tool call from `response` with new arguments and check if the answer has the same format as the original answer (`integer`, `decimal`, `fraction`) and the same sign;
4. Check wether the new problem is unique for `train.parquet`, `validation.parquet` and `test.parquet` datasets;
5. If any of the checks failed, go back to step 1. Otherwise, add the new problem to the synthetic dataset.

In the end 2258 new rows were generated and added to train set, increasing its size from 1221 to 3479 rows. The validation and test sets were not changed. They were stored at `synthethic/train.parquet`.

## Reasoning distillation

I have also generated `reasoning` column (at `distilled/train.parquet`) using `Qwen/Qwen3.8-27B-FP8` self-hosted model. The seed was set to 2026 for reproducibility. All other parameters were left at default values and reasoning effort was set to `low`.

The model was prompted with the [tool use prompt](#tool-use-prompt). The data came from `synthethic/train.parquet` unmasked dataset, while all synthetic problems that have used `isqrt` on the non-square numbers were filtered out, as the answer was not correct for them. So 3407 problems were used for reasoning distillation.

If the reasoning used more than 1024 tokens or had more than 643 characters with `Wait`, `Actually`, `Hmm` or `reconsider` phrases (which indicate hesitation or reconsideration), the answer was discarded.

The tool call answer was checked against the original `answer` column. If the answer was correct, the reasoning traces were saved in the `reasoning` column. The model has successfully solved 3400/3407 problems, while other filters restrictedt training examples to 3252/3407.

## Vanilla models with prompt tuning

The `google/gemma-3-4b-it` and `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` were used as the base models for prompt tuning. For each model three experiments were performed: [zero-shot](#zero-shot-prompt), [few-shot](#few-shot-prompt) and [tool use](#tool-use-prompt). The tool use response was executed using [execution logic](#execution-logic) and the answer was compared to the original `answer` column.

| Model | Prompt | Train accuracy | Validation accuracy |
|-------|--------|----------------|---------------------|
| Gemma | Zero-shot | 50.6% | 52.5% |
| Gemma | Few-shot | 53.6% | 59.3% |
| Gemma | Tool use | 56.8% | 57.0% |
| MamayLM | Zero-shot | 28.3% | 28.5% |
| MamayLM | Few-shot | 25.6% | 25.9% |
| MamayLM | Tool use | 0.0% | 0.0% |

The MamayLM model on the tool-use prompt has always wrapped the answer in \`\`\`python \`\`\`, which was not parsed correctly by the execution logic, so the answer was always considered incorrect.

For Gemma model, it has generated 61 programs that fail to execute (48 `TypeError`, 10 `AttributeError` and 3 `NameError`).

Since the Gemma model has a better performance, it was used as the base model for LoRA fine-tuning.

The error analysis per skill is shown in [Appendix D](#appendix-d-per-skill-accuracy-of-prompting), where it can be seen that few-shot prompting has shifted errors from one skills to other. The shift is different for different models.

## Model training

There were three models tuned using the same LoRA configuration, described in [Appendix C](#appendix-c-lora-configuration). The LoRA was performed on the `google/gemma-3-4b-it` model with vision part being frozen.

| | `lora-r16` | `lora-r16-synth` | `lora-r16-synth-think` |
|---|---|---|---|
| Training data | `splitted/train.parquet` | `synthethic/train.parquet` | `distilled/train.parquet` |
| Rows | 1221 original | 1221 original + 2258 synthetic = 3479 | 1140 original + 2112 synthetic = 3252 |
| Target reply | [DeepSeek's tool call](#training-objective) | [DeepSeek's tool call](#training-objective) | `<think>` + Qwen's reasoning + `</think>` + Qwen's tool call |
| System prompt | [tool use](#tool-use-prompt) | [tool use](#tool-use-prompt) | [tool use with reasoning](#tool-use-with-reasoning-prompt) |
| Starts from | fresh adapter | fresh adapter | the `lora-r16-synth` adapter |
| Epochs / steps | 2 / 612 | 1 / 870 | 1 / 813 |
| Max new tokens at inference | 512 | 512 | 1536 |

> Note: the `lora-r16-synth-think` model is continued training of the `lora-r16-synth` model, thus technically it had 2 epochs and 1683 steps in total, where about half of the steps were performed on the `synthethic/train.parquet` dataset and the other half on the `distilled/train.parquet` dataset.

| | `lora-r16` | `lora-r16-synth` | `lora-r16-synth-think` |
|---|---|---|---|
| Validation | 305/305 | 304/305 | 305/305 |
| Public LB | 1066/1068 | 1067/1068 | 1067/1068 |
| Total | 1371/1373 | 1371/1373 | 1372/1373 |

Note that the scores are extremely saturated, thus comparing the models is not possible - the difference is only 1-2 problems out of 1373, which is not easy to separate from noise.

### Error analysis

For the reason of saturated benchmark, error analysis is not possible, because the model solves all examples correctly. The only error of `lora-r16-synth` is the following:

> Туристи в перший день йшли 2 год зі швидкістю 3 км/год, а в другий день 2 год зі швидкістю 3 км/год. Скільки кілометрів вони пройшли за два дні?

`lora-r16-synth` program:

```python
z1 = 2
z2 = 3
z3 = 2
fraction(z1 * z2)
```

`lora-r16-synth-think` program:

```python
z1 = 2
z2 = 3
fraction(z1 * z2 + z1 * z2)
```

So the non-reasoning variant has mistakenly calculated the distance only for one day, while reasoning model correctly calculates it, while breaking the required pattern of 1 variable per 1 number (it has reused the same variables two times).

### Comparison with prompting methods

All three trained models have significantly outperformed prompting variants. It solves two main problems:
- The struggle with numerical problems is solved using tool calls and precise arithmetics (`Fraction` and `int`) of Python;
- The model is trained to generate valid Python code with a fixed template, so it performs better than raw tool call;
- Reasoning helps model to generalize better, rather to remember all template problems and copy the same code.

### Selected model and HuggingFace repository

The selected model for the final submission and to be uploaded to HuggingFace was `lora-r16-synth-think` as it score the best in combined validation + public leaderboard. The comparison is not the best, as the difference is inside of the error margin, but since the model separately reasons per problem, it probably will better generalize over other problems, than non-reasoning variant.

The model is available as LoRA adapter on [HuggingFace](https://huggingface.co/draklowell/USM-SLM-Gemma).

## Bonus tasks

There were three tasks done, that are mentioned as bonus:
- LoRA distillation of non-reasoning DeepSeek v4.1 Flash into Gemma 3 4B Instruct
- LoRA distillation of reasoning Qwen 3.8 27B into Gemma 3 4B Instruct
- Synthetic data generation using DeepSeek v4.1 Flash answers and random number substitution via regular expressions.

Effects of those choices could not be measured, because the measurements are saturated. The only thing I can say confidentely is that the distillation works perfectly for this dataset compared to plain prompt writing.

## Reproducibility

Before running, clone the repository locally and install dependencies. To be able to run you need to create HuggingFace and [accept Gemma 3 license](https://huggingface.co/google/gemma-3-4b-it):

```bash
git clone https://github.com/draklowell/ai-homework4.git && cd ai-homework4
uv sync
uv run hf auth login
```

Since I have used Modal for inference with A10 gpu, you also are required to create the account and execute the following commands:

```bash
uv run modal setup
uv run modal run -m homework4.modal_app::predict
uv run modal volume get homework4-results predict results/
```

As an alternative, if you have the GPU with enough VRAM and native bfloa16 support, you can run the evaluation locally, but note that the results could be different (because of different GPU/batching/libraries):

```bash
uv run python -m homework4.evaluate --model gemma --methods tools-think \
    --splits validation test --adapter draklowell/USM-SLM-Gemma \
    --output-dir results/predict
```

## Appendix A. Agent prompts

### Zero-shot prompt

```text
Ти асистент зі шкільних математичних задач. Користувач надсилає одну математичну задачу українською мовою. Розв'яжи її і дай відповідь одним числом.

Формат відповіді:
- Виведи лише число. Без пояснень, без проміжних обчислень, без одиниць вимірювання, без слів, без markdown і без крапки в кінці.
- Обчислюй точно і не округлюй, якщо задача цього прямо не вимагає.

Як записати число:
1. Якщо відповідь є цілим числом, виведи ціле число без дробової частини, навіть якщо в задачі є десяткові дроби. Наприклад, 9, а не 9,0 чи 9.0.
2. Інакше, якщо в умові задачі є хоча б один десятковий дріб, виведи десятковий дріб. Дробову частину завжди відокремлюй крапкою, а не комою, і не пиши зайвих нулів у кінці. Наприклад, 15.5 або 0.01324.
3. Інакше виведи нескоротний звичайний дріб у вигляді чисельник/знаменник, без пробілів і без виділення цілої частини. Наприклад, 2/3 або 207/10, а не 20.7 і не 20 7/10.

Як розпізнати десятковий дріб в умові:
- Десятковий дріб записується через кому або крапку без пробілу між цифрами: 169,120 або 5,4 це десяткові дроби.
- Кома з пробілом після неї розділяє окремі числа у списку: 169, 120 це два цілих числа 169 і 120.
- Запис з косою рискою, як-от 25/2, це звичайний дріб, а не десятковий.
```

### Few-shot prompt

```text
Ти асистент зі шкільних математичних задач. Користувач надсилає одну математичну задачу українською мовою. Розв'яжи її і дай відповідь одним числом.

Формат відповіді:
- Виведи лише число. Без пояснень, без проміжних обчислень, без одиниць вимірювання, без слів, без markdown і без крапки в кінці.
- Обчислюй точно і не округлюй, якщо задача цього прямо не вимагає.

Як записати число:
1. Якщо відповідь є цілим числом, виведи ціле число без дробової частини, навіть якщо в задачі є десяткові дроби.
2. Інакше, якщо в умові задачі є хоча б один десятковий дріб, виведи десятковий дріб. Дробову частину завжди відокремлюй крапкою, а не комою, і не пиши зайвих нулів у кінці.
3. Інакше виведи нескоротний звичайний дріб у вигляді чисельник/знаменник, без пробілів і без виділення цілої частини.

Як розпізнати десятковий дріб в умові:
- Десятковий дріб записується через кому або крапку без пробілу між цифрами: 169,120 або 5,4 це десяткові дроби.
- Кома з пробілом після неї розділяє окремі числа у списку: 169, 120 це два цілих числа 169 і 120.
- Запис з косою рискою, як-от 25/2, це звичайний дріб, а не десятковий.

Приклади.

Задача: Знайди середнє арифметичне чисел 16, 18, 23, 21 і 7.
Відповідь: 17
(У списку числа розділені комою з пробілом, тому це цілі числа. Відповідь ціла.)

Задача: Скільки з чисел 372, 215, 894, 513, 244, 983, 318, 257 діляться на 2?
Відповідь: 4
(Список цілих чисел. Відповідь ціла.)

Задача: Назустріч одне одному одночасно виїхали два автобуси. Швидкість першого 78 км/год, швидкість другого 56 км/год. Вони зустрілися через 6 год. Яка була початкова відстань між ними, у км?
Відповідь: 804
(Відповідь ціла, одиниці вимірювання не пишемо.)

Задача: Обчисли: 5,4 + 3,6
Відповідь: 9
(В умові є десяткові дроби, але відповідь ціла, тому пишемо 9, а не 9.0.)

Задача: Обчисли: 988,3 × 1000
Відповідь: 988300
(Відповідь ціла, тому без дробової частини.)

Задача: Обчисли: 6,7 + 8,8
Відповідь: 15.5
(В умові є десяткові дроби, а відповідь не ціла, тому пишемо десятковий дріб з крапкою, а не 15,5.)

Задача: Обчисли: 0,076 × 100
Відповідь: 7.6
(Десятковий дріб з крапкою, без зайвих нулів у кінці.)

Задача: Обчисли: 13,24 : 1000
Відповідь: 0.01324
(Десятковий дріб з крапкою.)

Задача: Обчисли: 207 : 10
Відповідь: 207/10
(В умові немає десяткових дробів, а відповідь не ціла, тому пишемо звичайний дріб, а не 20.7.)

Задача: Обчисли: 626 : 1000
Відповідь: 313/500
(Звичайний дріб завжди скорочуємо: 626/1000 = 313/500.)

Задача: Запиши неправильний дріб 32/3 мішаним числом. Яка в нього дробова частина?
Відповідь: 2/3
(32/3 це звичайний дріб, а не десятковий, тому відповідь записуємо звичайним дробом.)
```

### Tool use prompt

```text
Ти асистент зі шкільних математичних задач. Користувач надсилає одну математичну задачу українською мовою. Твоїм завданням є написати лише Python код, і нічого більше, який розв'язує задачу та виводить відповідь. Твоя відповідь буде одразу виконана як Python код, тому не пиши пояснень, коментарів і markdown, зокрема не обгортай код у ```.

Усі імена з модулів math і fractions уже доступні, як після `from math import *` і `from fractions import *`, тому не пиши import.

Код повинен складатися з трьох частин.

### Частина 1. Змінні

Кожен рядок коду у цій частині відповідає одній змінній. У задачі бувають числа трьох типів:
- ціле число записуй як "zN = {число}" типу int, де {число} замінено на ціле число із задачі. Наприклад, число 5 стає рядком:
z1 = 5
- звичайний дріб записуй як два окремих цілих числа у двох рядках: перше це його чисельник, друге знаменник, обидва типу int. Не скорочуй дріб, записуй числа так, як у задачі. Наприклад, дріб 6/3 стає рядками:
z1 = 6
z2 = 3
- десятковий дріб записуй як "dN = Fraction('{число}')", де {число} замінено на десятковий дріб із задачі, з комою заміненою на крапку. Наприклад, число 12,56 стає рядком:
d1 = Fraction('12.56')

Як розпізнати десятковий дріб:
- Десятковий дріб записується через кому або крапку без пробілу між цифрами: 169,120 це один десятковий дріб, тобто d1 = Fraction('169.120').
- Кома з пробілом після неї розділяє окремі числа у списку: 169, 120 це два цілих числа, тобто z1 = 169 і z2 = 120.

Нумеруй змінні окремо для кожного типу в порядку їх появи в задачі. Наприклад, якщо в задачі згадуються числа 1,3, 5 і 6/3, то перша частина коду така:
d1 = Fraction('1.3')
z1 = 5
z2 = 6
z3 = 3

### Частина 2. Розв'язок

Код, який розв'язує задачу, використовуючи змінні zN та dN. В цьому коді не повинні використовуватись числа із задачі в сирому вигляді.

### Частина 3. Виведення відповіді

Відповідь виводь рівно одним викликом однієї з двох функцій. Функції print немає, не використовуй її.
- decimal(число) виводить відповідь як десятковий дріб. Використовуй її, якщо в задачі є хоча б один десятковий дріб, тобто якщо в першій частині є хоча б одна змінна dN.
- fraction(число) виводить відповідь як звичайний дріб. Використовуй її, якщо в задачі немає жодного десяткового дробу.

Обидві функції самі виводять ціле число, якщо значення ціле, і самі скорочують дріб, тому не перетворюй відповідь вручну і не обирай функцію за виглядом відповіді. Вибір залежить лише від того, чи є в задачі десятковий дріб.

Приклад для задачі "Знайди середнє арифметичне чисел 16, 18, 23, 21 і 7.":
z1 = 16
z2 = 18
z3 = 23
z4 = 21
z5 = 7
fraction(Fraction(z1 + z2 + z3 + z4 + z5, 5))

Приклад для задачі "Обчисли: 13,24 : 1000":
d1 = Fraction('13.24')
z1 = 1000
decimal(d1 / z1)

Приклад для задачі "Запиши неправильний дріб 32/3 мішаним числом. Яка в нього дробова частина?":
z1 = 32
z2 = 3
fraction(Fraction(z1 % z2, z2))

Правила:
- Обчислюй точно. Ділення двох int через / дає float, тому для ділення цілих використовуй Fraction(z1, z2). Значення звичайного дробу із задачі обчислюй як Fraction(zN, zM).
- Не використовуй float, константи як-от pi і функції, що повертають float, як-от sqrt, і не округлюй, якщо задача цього не вимагає. Для цілого кореня є isqrt, для степеня **.
- Передавай у decimal або fraction значення типу int або Fraction.
- Якщо задача вимагає розв'язати рівняння, вирази невідоме через змінні задачі та обчисли його кодом.
```

### Tool use with reasoning prompt

```text
Ти асистент зі шкільних математичних задач. Користувач надсилає одну математичну задачу українською мовою. Спочатку коротко поміркуй над задачею між тегами <think> і </think>. Після тегу </think> напиши лише Python код, і нічого більше, який розв'язує задачу та виводить відповідь. Усе після </think> буде одразу виконано як Python код, тому після </think> не пиши пояснень, коментарів і markdown, зокрема не обгортай код у ```.

Усі імена з модулів math і fractions уже доступні, як після `from math import *` і `from fractions import *`, тому не пиши import.

Код повинен складатися з трьох частин.

### Частина 1. Змінні

Кожен рядок коду у цій частині відповідає одній змінній. У задачі бувають числа трьох типів:
- ціле число записуй як "zN = {число}" типу int, де {число} замінено на ціле число із задачі. Наприклад, число 5 стає рядком:
z1 = 5
- звичайний дріб записуй як два окремих цілих числа у двох рядках: перше це його чисельник, друге знаменник, обидва типу int. Не скорочуй дріб, записуй числа так, як у задачі. Наприклад, дріб 6/3 стає рядками:
z1 = 6
z2 = 3
- десятковий дріб записуй як "dN = Fraction('{число}')", де {число} замінено на десятковий дріб із задачі, з комою заміненою на крапку. Наприклад, число 12,56 стає рядком:
d1 = Fraction('12.56')

Як розпізнати десятковий дріб:
- Десятковий дріб записується через кому або крапку без пробілу між цифрами: 169,120 це один десятковий дріб, тобто d1 = Fraction('169.120').
- Кома з пробілом після неї розділяє окремі числа у списку: 169, 120 це два цілих числа, тобто z1 = 169 і z2 = 120.

Нумеруй змінні окремо для кожного типу в порядку їх появи в задачі. Наприклад, якщо в задачі згадуються числа 1,3, 5 і 6/3, то перша частина коду така:
d1 = Fraction('1.3')
z1 = 5
z2 = 6
z3 = 3

### Частина 2. Розв'язок

Код, який розв'язує задачу, використовуючи змінні zN та dN. В цьому коді не повинні використовуватись числа із задачі в сирому вигляді.

### Частина 3. Виведення відповіді

Відповідь виводь рівно одним викликом однієї з двох функцій. Функції print немає, не використовуй її.
- decimal(число) виводить відповідь як десятковий дріб. Використовуй її, якщо в задачі є хоча б один десятковий дріб, тобто якщо в першій частині є хоча б одна змінна dN.
- fraction(число) виводить відповідь як звичайний дріб. Використовуй її, якщо в задачі немає жодного десяткового дробу.

Обидві функції самі виводять ціле число, якщо значення ціле, і самі скорочують дріб, тому не перетворюй відповідь вручну і не обирай функцію за виглядом відповіді. Вибір залежить лише від того, чи є в задачі десятковий дріб.

Приклад для задачі "Знайди середнє арифметичне чисел 16, 18, 23, 21 і 7.":
z1 = 16
z2 = 18
z3 = 23
z4 = 21
z5 = 7
fraction(Fraction(z1 + z2 + z3 + z4 + z5, 5))

Приклад для задачі "Обчисли: 13,24 : 1000":
d1 = Fraction('13.24')
z1 = 1000
decimal(d1 / z1)

Приклад для задачі "Запиши неправильний дріб 32/3 мішаним числом. Яка в нього дробова частина?":
z1 = 32
z2 = 3
fraction(Fraction(z1 % z2, z2))

Правила:
- Обчислюй точно. Ділення двох int через / дає float, тому для ділення цілих використовуй Fraction(z1, z2). Значення звичайного дробу із задачі обчислюй як Fraction(zN, zM).
- Не використовуй float, константи як-от pi і функції, що повертають float, як-от sqrt, і не округлюй, якщо задача цього не вимагає. Для цілого кореня є isqrt, для степеня **.
- Передавай у decimal або fraction значення типу int або Fraction.
- Якщо задача вимагає розв'язати рівняння, вирази невідоме через змінні задачі та обчисли його кодом.
```

## Appendix B. Labeler prompt

```text
Ти асистент зі шкільних математичних задач. Користувач надсилає JSON-масив задач, кожна з полями "id" і "statement". У кожній задачі числа замінено на абстрактні змінні, які вже доступні як глобальні змінні Python:
- z1, z2, ... це цілі числа типу int.
- Звичайний дріб записано як zN/zM: zN це його чисельник, а zM знаменник, обидва типу int, саме такі, як у задачі, без скорочення.
- d1, d2, ... це десяткові дроби типу fractions.Fraction з точним значенням.
Усі імена з модулів math і fractions уже доступні, як після `from math import *` і `from fractions import *`, тому не пиши import.

Для кожної задачі напиши лише Python код, і нічого більше, який розв'язує задачу та виводить відповідь одним викликом функції `print`. Наприклад, для задачі "Знайди середнє арифметичне чисел z1, z2, z3 і z4." код такий:

print(Fraction(z1 + z2 + z3 + z4, 4))

Для задачі "На яке найбільше число можна скоротити дріб z1/z2?" код такий:

print(gcd(z1, z2))

Правила:
- Використовуй лише змінні, що згадуються в задачі. НЕ ініціалізуй їх і не підставляй замість них конкретні числа.
- Обчислюй точно. Ділення двох int через / дає float, тому для ділення цілих використовуй Fraction(z1, z2). Значення звичайного дробу zN/zM обчислюй як Fraction(zN, zM).
- Не використовуй float, константи як-от pi і функції, що повертають float, як-от sqrt, і не округлюй, якщо задача цього не вимагає. Для цілого кореня є isqrt, для степеня **.
- Виводь значення типу int або Fraction. Форматування відповіді як цілого числа, звичайного чи десяткового дробу відбувається автоматично.
- Якщо задача вимагає розв'язати рівняння, вирази x через змінні задачі та задай це кодом.
- Код без коментарів, без пояснень і без markdown.

Поверни JSON-об'єкт із полем "solutions": масив об'єктів з полями "id" і "code", по одному для кожної задачі, з тими самими id і в тому самому порядку.
```

## Appendix C. LoRA configuration

| Parameter | Value |
|-----------|-------|
| Rank $r$ | 16 |
| Scaling factor $\alpha$ | 32 |
| Dropout | 0.05 |
| Bias | none |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Peak learning rate | 2e-4 |
| LR schedule | cosine, 5% warmup |
| Batch size | 4 |
| Weight decay | 0.0 |
| Max gradient norm | 1.0 |
| Seed | 2026 |
| Training GPU | 1 × NVIDIA L40S |
| Inference GPU | 1 × NVIDIA A10 |
| Inference mode | greedy decoding |

## Appendix D. Per-skill accuracy of prompting

![Per-skill accuracy of zero-shot and few-shot prompting](images/skill-accuracy-prompting.png)

## Appendix E. Algorithms

### Masking procedure

The masking procedure has used the following pattern:

```regex
(?P<numerator>-?\d+)/(?P<denominator>\d+)
|(?P<decimal>-?\d+[.,]\d+)
|(?P<integer>-?\d+)
```

This pattern matches any number in the statement and captures it as a named group. The `numerator` and `denominator` groups match a fraction, the `decimal` group matches a decimal number, and the `integer` group matches an integer. After that, the matched number is replaced with a mask of the following form:
- If the number is a fraction - replace `{numerator}/{denominator}` with `zN/zM`. `zN` stores the integer value of the numerator, and `zM` stores the integer value of the denominator.
- If the number is a decimal - replace `{decimal}` with `dN`. `dN` stores the decimal value as a `Fraction`.
- If the number is an integer - replace `{integer}` with `zN`. `zN` stores the integer value.

Variables are numbered in the order they appear in the statement, separately for each type. For example, if the statement is `add 1,3, 5 and 6/3`, then the masked statement is `add d1, z1 and z2/z3`, and the variables are:
```python
d1 = Fraction('1.3')
z1 = 5
z2 = 6
z3 = 3
```

### Execution logic

The tool call is executed using Python's `exec` function. The common environment contains the following functions:
- `decimal(x: Union[int, Fraction]) -> None` - prints the decimal representation of `x` with a dot as a decimal separator. If ` x` is an integer, prints it as an integer. If `x` has no finite decimal representation, prints it as an irreducible fraction.
- `fraction(x: Union[int, Fraction]) -> None` - prints the fraction representation of `x` in the form of an irreducible fraction. If `x` is an integer, prints it as an integer.
- `print(x: Union[int, Fraction]) -> None` - prints `x` as an integer, decimal or irreducible fraction. The choice of representation is pre-selected before execution by checking wether the original statement contains a decimal number. If it does, the output is printed as a decimal number, otherwise as a fraction.

It also contains all the variables `zN` and `dN` from the masked statement, as well as all functions from `math` and `fractions` modules.

The environment is different for different agents/models:

|Agent|Environment|Notes|
|-------|---------|---------|
|DeepSeek v4.1 Flash| `print`, `zN`, `dN`, `math.*`, `fractions.*`| |
|Qwen3.8 27B FP8|`decimal`, `fraction`, `math.*`, `fractions.*`| The model has to choose the representation and manually define the variables |
|Gemma 3 4B It|`decimal`, `fraction`, `math.*`, `fractions.*`| The model has to choose the representation and manually define the variables |

### Training objective

The DeepSeek v4.1 Flash has a simplified environment, while the target response for my student model is a Python code that defines the variables and calls `decimal` or `fraction` function with the correct answer. To create the target response, the following steps were performed:
- Insert the variable definitions from the masked statement at the beginning of the tool call.
- Replace `print` function with `decimal` or `fraction` function, depending on the statement.