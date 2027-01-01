# SchemaShift

Fine-tuning small language models for text-to-SQL: accuracy, robustness and inference cost.

## Question

Can a small fine-tuned model approach the execution accuracy of a larger model at a lower inference cost per correct answer? And how much accuracy does each model keep when the schema presentation changes?

A question that looks easy on a benchmark can get harder when the relevant table sits among unrelated ones, or when column names say little about their content. SchemaShift tests whether fine-tuning on clean schemas improves accuracy while making the model more sensitive to such changes. A mixed or negative result is still a useful result.

## Setup

The task is to generate SQL from a database schema and a natural language question. Data comes from [Spider 1.0](https://yale-lily.github.io/spider) and answers are checked by executing the SQL on the SQLite databases.

Three instruction-tuned models from the Mistral family are compared:

| Model | Description | Role |
|---|---|---|
| Ministral 3B | `Ministral-3-3B-Instruct-2512-BF16`, as released | Control |
| Ministral 3B LoRA | Ministral 3B with a LoRA adapter trained on Spider | Specialised model |
| Ministral 8B | `Ministral-3-8B-Instruct-2512-BF16`, as released | Reference |

Data splits:
- **Training**: the official Spider training split, minus the validation databases (131 databases, 7,796 examples).
- **Validation**: 15 whole databases held out from training (863 examples, about 10%), used for all tuning decisions. They were picked with a fixed seed (42), and the database IDs are in `data/splits/`.
- **Final evaluation**: the official development split, run once after everything is frozen.

## Prompt format

Every model gets the same zero-shot chat prompt: a fixed system message, then the schema (one table per line with column types and `PK` markers, followed by the foreign keys) and the question. The Ministral chat templates are used as they ship with the checkpoints, and the 3B and 8B tokenizers give identical tokens. A typical prompt is about 300 tokens. The longest, `baseball_1`, is about 2,000. Training sequences all fit in 2048 tokens, and 256 new tokens is enough for generation.

## Evaluation

A prediction is correct if it returns the same result as the reference query on the original SQLite database (execution accuracy). Predictions run on read-only connections with a timeout, and invalid SQL, empty predictions and timeouts count as failures. Row order only matters if the reference has an `ORDER BY`, duplicate rows are counted and columns can be in a different order. The comparison is adapted from the [Spider test-suite evaluator](https://github.com/taoyds/test-suite-sql-eval), but it is not identical to it (for example `DISTINCT` is kept), and Test Suite Accuracy is not implemented, so a wrong query can still match by chance on a single database. For renamed tables, the prediction runs on a temporary copy of the database with renamed tables, so no SQL is rewritten. Internal SQLite tables (`sqlite_sequence` in `world_1`) keep their names.

Models often wrap their SQL in a Markdown code fence even when told not to, and SQLite rejects the fence. Every prediction is therefore scored twice: as written (raw) and after removing a fence that encloses the whole answer (normalised). Nothing else is cleaned. Normalised execution accuracy is the main metric, and raw accuracy and the fence rate are diagnostics.

## Experiments

- **E1, quality**: execution accuracy of Ministral 3B, Ministral 3B LoRA and Ministral 8B on the full development split, broken down by query features (joins, nesting, aggregations).
- **E2, robustness to schema changes**: all 1,034 development examples under five conditions, each changing one thing: clean, +3, +5 or +10 distractor tables from other databases (three random seeds, 42, 123 and 456, with cumulative selections), and neutral table names (`t1`, `t2`, ...) with the column names kept. Renaming can remove information, so it is reported separately from the distractors. The perturbations are only used at evaluation time, never in training. Longer prompts also mean more input tokens, which matters when reading the latency results.
- **E3, latency and cost**: median and P95 generation time, and estimated GPU cost per 1,000 correct answers.

Results come with 95% confidence intervals from a bootstrap over databases.

## Baseline results

Ministral 3B and 8B, before any fine-tuning, on the 863 clean validation questions (greedy decoding, BF16, one request at a time on an NVIDIA A40). Details are in `notebooks/06_baseline_inference.ipynb` and `notebooks/07_baseline_evaluation.ipynb`.

| | Ministral 3B | Ministral 8B |
|---|---|---|
| Normalised execution accuracy | 53.5% | 62.7% |
| Raw execution accuracy | 2.1% | 33.0% |
| Predictions inside a Markdown fence | 96.4% | 54.6% |
| Median / P95 latency | 1.36 s / 2.83 s | 1.74 s / 3.72 s |
| Total generation time | 21.0 min | 26.7 min |
| Cost per 1,000 correct answers | $0.45 | $0.48 |

- The 8B is 9.2 points better (79 more correct predictions), and the 3B is only 7.8% cheaper per correct answer even though its median latency is 21% lower, because it is wrong more often. The cost uses an A40 price of $0.59 per hour and covers generation only, for one request at a time.
- Both models ignore the "SQL only" instruction often, so the raw accuracy mostly measures formatting.
- `GROUP BY` and `ORDER BY` queries are the hardest for both models, and set operations have the largest gap between them. Schema size alone does not explain the differences between databases.
- 82% of the 3B failures are queries that run and return a wrong result, and only 71 are execution errors.
- One validation reference (`baseball_1`, awards in 1960 and 1961) looks wrong, because it joins two tables without a condition. It was left unchanged.

These are single runs on the validation split, with no confidence intervals yet. The summary table is in `results/metrics/baseline_validation.csv`.

## Fine-tuning results

Ministral 3B LoRA is Ministral 3B (same pinned revision) with a LoRA adapter trained on the 7,796 training examples (`notebooks/08_finetuning_preparation.ipynb`, `notebooks/09_lora_finetuning.ipynb`). The loss is computed on the SQL answer only, which is 10.7% of the training tokens.

| Setting | Value |
|---|---|
| LoRA | rank 16, alpha 32, dropout 0.05, on the 7 attention and MLP projections of the 26 language-model layers (the vision tower is not touched) |
| Trainable parameters | 24.7 M (0.64% of the model) |
| Epochs / optimiser updates | 2 / 488 (effective batch size 32 = 4 x 8 accumulation) |
| Optimiser | AdamW, learning rate 1e-4, cosine schedule, 5% warm-up, weight decay 0.01, gradient clipping at 1.0 |
| Precision / seed | BF16 / 42 |
| Hardware / duration | one NVIDIA H100 80 GB, 14.8 min (887 s), no interruption |

| | Epoch 1 | Epoch 2 |
|---|---|---|
| Validation loss | 0.279 | 0.321 |

- The training loss falls from 1.14 (first logged step) to 0.04 at the end. The mean over the whole run is 0.118.
- The validation loss is higher after epoch 2 than after epoch 1 while the training loss keeps falling, which points to some overfitting to the training databases. Both epoch checkpoints were therefore evaluated (next section), because the loss does not measure execution accuracy.
- Training ran on an H100, unlike the baseline inference (A40). The training time says nothing about inference cost, which will be measured on the A40.

![Training and validation loss, and learning rate](results/figures/lora_training_curves.png)

The log is in `results/metrics/lora_training_log.csv`. The adapter is in `checkpoints/ministral_3b_lora/final/` and is not in Git.

## LoRA evaluation results

Both checkpoints (`checkpoint-244` at the end of epoch 1 and `checkpoint-488` at the end of epoch 2) generated SQL for the 863 clean validation questions under the same conditions as the baselines: same prompt, same A40, BF16, greedy decoding, one request at a time, adapter merged into the base weights (`notebooks/10_lora_inference.ipynb`). They are scored with the same method as the baselines (`notebooks/11_lora_evaluation.ipynb`).

| | 3B | LoRA epoch 1 | LoRA epoch 2 | 8B |
|---|---|---|---|---|
| Normalised execution accuracy | 53.5% | 65.5% | **68.3%** | 62.7% |
| Raw execution accuracy | 2.1% | 65.5% | 68.3% | 33.0% |
| Predictions inside a Markdown fence | 96.4% | 0.0% | 0.0% | 54.6% |
| Wrong results / execution errors | 330 / 71 | 250 / 48 | 232 / 42 | 270 / 52 |
| Mean generated tokens | 58.3 | 36.7 | 39.2 | 53.4 |
| Median / P95 latency | 1.36 s / 2.83 s | 0.82 s / 2.07 s | 0.91 s / 2.15 s | 1.74 s / 3.72 s |
| Cost per 1,000 correct answers | $0.45 | $0.24 | $0.24 | $0.48 |

![Raw and normalised execution accuracy](results/figures/lora_accuracy_raw_vs_normalised.png)

- Epoch 2 is the best checkpoint on accuracy and was selected (`results/metrics/selected_checkpoint.json`), even though its validation loss is higher. Loss and execution accuracy do not rank the checkpoints the same way.
- Compared with the original 3B, epoch 2 corrects 183 predictions and breaks 56, a net gain of 127 correct answers (+14.7 points). Epoch 1 corrects 176 and breaks 73 (+11.9 points). It also beats the 8B by 5.6 points (48 more correct predictions).
- The fine-tuned models never use a Markdown fence, so their raw and normalised accuracy are equal. The gain over the 3B in normalised accuracy is therefore a gain in the SQL, not only in formatting.
- Both the wrong results and the execution errors go down, so the fine-tuning improves the correctness of the queries and not only their syntax.
- The answers are 33% to 37% shorter in mean tokens, the median latency is 33% (epoch 2) to 40% (epoch 1) lower than for the 3B, and the cost per correct answer is about 45% lower than the 3B and 50% lower than the 8B. The cost is only the generation time on an A40 at $0.59 per hour. It excludes the fine-tuning, model loading, adapter merging, storage and idle time.

![Normalised accuracy by SQL operation](results/figures/lora_accuracy_by_sql_operation.png)

- The biggest gains are on `GROUP BY` (35.2% to 67.8%) and `ORDER BY` (37.0% to 64.2%, with epoch 1 at 66.1%), the two categories that were the hardest for the baselines. Set operations improve the least (33.3% to 42.9%) and stay below the 8B (46.0%). The categories overlap and some are small (63 set operations, 43 `HAVING`), so these are patterns and not tests.

![Normalised accuracy against median latency](results/figures/lora_accuracy_vs_latency.png)

These are single runs on the validation split, which was also used to pick the checkpoint, with no confidence intervals yet. The comparison table is in `results/metrics/lora_validation_comparison.csv`. The robustness to schema changes and the final evaluation on the development split come next.

## Robustness preparation

The checkpoint is now fixed, and the schemas for the final evaluation are prepared in `notebooks/12_robustness_preparation.ipynb`: 11 variants of each of the 20 development databases (clean, three distractor levels with three seeds each, and renamed tables). This gives 11,374 predictions per model. No model has been run on them yet.

| | Clean | +3 tables | +5 tables | +10 tables | Renamed |
|---|---|---|---|---|---|
| Mean input tokens | 267 | 356 | 425 | 572 | 264 |

The longest prompt has 1,061 tokens, well within the limit of 3,840. The lengths are in `results/metrics/robustness_prompt_lengths.csv`.

## Repository layout

```
data/          raw Spider data and prepared robustness inputs (not in Git), and data/splits/ with the train and validation database IDs
notebooks/     01_exploration, 02_data_preparation, 03_prompt_construction, 04_schema_perturbations, 05_sql_evaluation, 06_baseline_inference, 07_baseline_evaluation, 08_finetuning_preparation, 09_lora_finetuning, 10_lora_inference, 11_lora_evaluation, 12_robustness_preparation
src/           dataset, prompts, perturbations, evaluation, inference, training
results/       metrics, figures and the predictions (results/predictions)
checkpoints/   LoRA adapters (not in Git)
docs/          proposal, architecture, lab notebook
```

Only some of this exists so far, the rest is added as each step needs it.

## Workflow

Development and scoring happen on a Mac. Training and generation run on a rented GPU. The two sides only exchange a JSONL file of predictions, so scoring and charts can be redone without another GPU run.

## Setup

```
uv sync
```

Download Spider 1.0 and place it in `data/raw/spider/` (it should contain `train_spider.json`, `train_others.json`, `tables.json` and `database/`). The data is not tracked in Git.

## Status

- [x] Dataset exploration (`notebooks/01_exploration.ipynb`)
- [x] Training and validation split by database (`notebooks/02_data_preparation.ipynb`)
- [x] Prompt format and token lengths (`notebooks/03_prompt_construction.ipynb`)
- [x] Schema perturbations: distractor tables and renamed tables (`notebooks/04_schema_perturbations.ipynb`)
- [x] SQL execution scoring (`notebooks/05_sql_evaluation.ipynb`)
- [x] Baseline inference and evaluation of Ministral 3B and 8B (`notebooks/06_baseline_inference.ipynb`, `notebooks/07_baseline_evaluation.ipynb`)
- [x] LoRA training of Ministral 3B (`notebooks/08_finetuning_preparation.ipynb`, `notebooks/09_lora_finetuning.ipynb`)
- [x] Inference and evaluation of Ministral 3B LoRA on the validation split (`notebooks/10_lora_inference.ipynb`, `notebooks/11_lora_evaluation.ipynb`)
- [x] Preparation of the robustness experiments (`notebooks/12_robustness_preparation.ipynb`)
- [ ] Final evaluation, analysis and report

## Author

Hissein Doudou
