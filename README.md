# SchemaShift

Fine-tuning small language models for text-to-SQL: accuracy, robustness and inference cost.

## Question

Can a small fine-tuned model approach the execution accuracy of a larger model at a lower inference cost per correct answer? And how much accuracy does each model keep when the schema presentation changes?

A question that looks easy on a benchmark can get harder when the relevant table sits among unrelated ones, or when column names say little about their content. SchemaShift tests whether fine-tuning on clean schemas improves accuracy while making the model more sensitive to such changes. A mixed or negative result is still a useful result.

## Setup

The task is to generate SQL from a database schema and a natural language question. Data comes from [Spider 1.0](https://yale-lily.github.io/spider) and answers are checked by executing the SQL on the SQLite databases.

Three instruction-tuned models from the Mistral family are compared:

| Label | Model | Role |
|---|---|---|
| A | Small model (~3B), as released | Control |
| B | Model A with a LoRA adapter trained on Spider | Specialised model |
| C | Larger model (~7-8B), as released | Reference |

Data splits:
- **Training**: the official Spider training split, minus the validation databases (131 databases, 7,796 examples).
- **Validation**: 15 whole databases held out from training (863 examples, about 10%), used for all tuning decisions. They were picked with a fixed seed (42), and the database IDs are in `data/splits/`.
- **Final evaluation**: the official development split, run once after everything is frozen.

## Prompt format

Every model gets the same zero-shot chat prompt: a fixed system message, then the schema (one table per line with column types and `PK` markers, followed by the foreign keys) and the question. The Ministral chat templates are used as they ship with the checkpoints, and the 3B and 8B tokenizers give identical tokens. A typical prompt is about 300 tokens. The longest, `baseball_1`, is about 2,000. Training sequences all fit in 2048 tokens, and 256 new tokens is enough for generation.

## Experiments

- **E1, quality**: execution accuracy of A, B and C on the full development split, broken down by query features (joins, nesting, aggregations).
- **E2, robustness to messy schemas**: the same ~200 development examples with four schema presentations: clean, shuffled table and column order, distractor tables from other databases, and neutral renaming (`t1`, `c1`, ...). Renaming can remove information, so it is reported separately.
- **E3, latency and cost**: median and P95 generation time, and estimated GPU cost per 1,000 correct answers.

Results come with 95% confidence intervals from a bootstrap over databases.

## Repository layout

```
data/          raw Spider data (not in Git) and data/splits/ with the train and validation database IDs
notebooks/     01_exploration, 02_data_preparation, 03_prompt_construction, 04_results (planned)
src/           dataset, prompts, perturbations, training, inference, evaluation, metrics
results/       metrics and figures (raw predictions stay private)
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
- [ ] Schema perturbations
- [ ] SQL execution scoring
- [ ] Baselines for models A and C
- [ ] LoRA training of model B
- [ ] Final evaluation, analysis and report

## Author

Hissein Doudou
