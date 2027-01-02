# SchemaShift

Fine-tuning small language models for text-to-SQL and evaluating their robustness to database schema changes.

![Python 3.14](https://img.shields.io/badge/Python-3.14-lightgrey?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.16-lightgrey?style=flat-square&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.27-lightgrey?style=flat-square&logo=huggingface&logoColor=white)
![PEFT](https://img.shields.io/badge/PEFT-0.22-lightgrey?style=flat-square)
![SQLite](https://img.shields.io/badge/SQLite-evaluation-lightgrey?style=flat-square&logo=sqlite&logoColor=white)

I started this project with two questions:

1. Can a fine-tuned 3B language model outperform a pretrained 8B model on text-to-SQL?
2. How does fine-tuning affect robustness when the database schema changes?

I fine-tuned Ministral 3B with LoRA on the Spider 1.0 dataset and compared it with the pretrained Ministral 3B and 8B models.

The main findings on the Spider development split are:

- Fine-tuning raised the execution accuracy of Ministral 3B from 58.1% to 77.1%.
- On the original schemas, the fine-tuned 3B scored 7.4 percentage points higher than the pretrained 8B.
- Adding ten random tables to the schema reduced its accuracy by only about 0.8 points. Renaming the tables cost it 7.0 points.
- Its median generation latency was 48.8% lower than that of the 8B.

![Grouped bar chart of execution accuracy for Ministral 3B, Ministral 3B LoRA and Ministral 8B on clean schemas, with 3, 5 and 10 extra tables, and with renamed tables](results/figures/execution_accuracy.svg)

## 1. Motivation

Text-to-SQL means turning a question in plain English into a SQL query that a database can run. The model gets the question and the database schema, which is the list of tables and columns.

Here is a question from Spider, with a shortened version of its schema:

```text
Schema:   singer(Singer_ID, Name, Country, Song_Name, Song_release_year, Age, Is_male)
Question: Show the name and the release year of the song by the youngest singer.
```

```sql
SELECT song_name, song_release_year FROM singer ORDER BY age LIMIT 1
```

Larger models are usually slower and more expensive to run, so I wanted to know if a small specialised model could compete with one. I was also worried that specialising it might make it depend more on the kind of schemas it saw in training.

## 2. Dataset and setup

[Spider](https://yale-lily.github.io/spider) is a text-to-SQL dataset with questions over many different SQLite databases. I split it by database, so that no database appears in more than one part. This way the model is tested on unseen schemas and cannot simply remember table and column names.

| Split | Questions | Databases | Purpose |
|---|---:|---:|---|
| Training | 7,796 | 131 | Fine-tuning |
| Validation | 863 | 15 | Checkpoint selection |
| Development | 1,034 | 20 | Final evaluation |

The first two come from Spider's training files and the third is the official development split. I did not use the test split.

I compared three models:

- [Ministral 3B Instruct](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16), pretrained
- [Ministral 3B LoRA](https://huggingface.co/hissein02/Ministral-3B-Text2SQL-LoRA), the same model after my fine-tuning
- [Ministral 8B Instruct](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16), pretrained

All three receive the same prompt. It contains the full schema (one table per line with column types and primary keys, then the foreign keys) followed by the question, and asks for SQL only.

```mermaid
flowchart TD
    A["Spider 1.0"] --> B["Training split"]
    A --> C["Validation split"]
    A --> D["Development split"]
    B --> E["LoRA fine-tuning"]
    E --> F["Checkpoint selection"]
    C --> F
    D --> G["Clean and perturbed schemas"]
    F --> H["Baseline and fine-tuned inference"]
    G --> H
    H --> I["SQL execution and evaluation"]
    I --> J["Statistical analysis"]
```

## 3. Fine-tuning with LoRA

LoRA (low-rank adaptation) keeps the original weights of the model frozen and trains small extra matrices next to some of its layers. It needs little memory and leaves the base model unchanged for comparison. I added the adapter only to the attention and feed-forward layers of the language model.

The loss is computed only on the SQL answer, not on the instructions, schema or question. Each batch is padded to its longest example (dynamic padding), which wastes less computation.

| Setting | Value |
|---|---|
| Base model | Ministral 3B Instruct (BF16) |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Trainable parameters | 24.7 million (0.64%) |
| Learning rate | 1e-4, cosine decay |
| Effective batch size | 32 |
| Epochs | 2 (488 updates) |
| Precision | BF16 |
| Training GPU | NVIDIA H100 80GB |
| Training duration | 14.8 minutes |

| Checkpoint | Validation loss | Validation execution accuracy |
|---|---:|---:|
| Epoch 1 | 0.2788 | 65.5% |
| Epoch 2 | 0.3209 | 68.3% |

![Training and validation loss of Ministral 3B LoRA over two epochs, next to its validation execution accuracy, starting from the pretrained model at epoch 0](results/figures/lora_training_curves.svg)

The validation loss went up in the second epoch while the accuracy improved. The loss compares tokens with one reference query, whereas accuracy accepts any query that returns the right result. I selected the epoch 2 checkpoint (`checkpoint-488`) on validation execution accuracy. This does not rule out some overfitting.

The selected adapter is [available on Hugging Face](https://huggingface.co/hissein02/Ministral-3B-Text2SQL-LoRA), with an example of how to load it.

More detail is in the [training](notebooks/09_lora_finetuning.ipynb) and [checkpoint evaluation](notebooks/11_lora_evaluation.ipynb) notebooks.

## 4. Schema perturbations

A perturbation is a controlled change to the schema in the prompt. Questions and reference queries stay the same, and I only used changed schemas for evaluation, never for training.

**Distractor tables.** I added 3, 5 or 10 unrelated tables taken from training databases. For each database, ten tables are picked at random and appended after the original ones, without foreign keys. The smaller levels use the first 3 or 5 of them. I repeated this with three random seeds. The extra tables exist only in the prompt, so a query that uses one fails.

**Table renaming.** Table names are replaced with `t1`, `t2`, `t3` and so on, while column names stay the same. Predictions for this condition are executed against renamed copies of the SQLite databases.

As an illustration, this is how the table list of one database changes (columns are left out):

| Version | Tables in the prompt |
|---|---|
| Original | `stadium`, `singer`, `concert`, `singer_in_concert` |
| With 3 distractors | `stadium`, `singer`, `concert`, `singer_in_concert`, `pilot`, `employee`, `track` |
| Renamed | `t1`, `t2`, `t3`, `t4` |

Altogether, three models and five conditions (with three seeds for each distractor level) gave 33 inference experiments and 34,122 predictions.

## 5. Results

### 5.1 Execution accuracy

To check a prediction, I run it and the reference query on the SQLite database and compare the results. Duplicate rows count, column order is ignored, and row order matters only if the reference uses `ORDER BY`. This is inspired by the Spider test-suite evaluator, but it is a simpler version and my scores are not official Spider scores.

The main metric is normalised execution accuracy. The pretrained models often wrap their SQL in Markdown code fences, which SQLite cannot run. Normalisation removes a fence around the whole answer and changes nothing else. On clean schemas, 91.0% of the 3B answers and 42.3% of the 8B answers had one. The fine-tuned model never added one.

As the chart at the top shows, fine-tuning moves the 3B model from below the 8B to above it in every condition, though the margin is smaller with renamed tables.

### 5.2 Robustness

For each model, I measure the drop against its own clean score, in percentage points:

> Accuracy drop = Clean execution accuracy − Perturbed execution accuracy

![Chart of the accuracy drop of each model under 3, 5 and 10 extra tables and under table renaming, with 95% confidence intervals](results/figures/robustness_degradation.svg)

The distractors had little effect: every model lost less than one point on average, even with ten extra tables. Renaming hurt all three more, and the fine-tuned model the most. Its renaming drop is also the only one whose confidence interval stays above zero. That does not by itself show that it drops more than the others, which is tested in section 6.

### 5.3 Prediction stability

A small net drop can hide many answers changing in both directions. To look at this, I took the 538 questions that both 3B models answered correctly on clean schemas, and counted how many each still got right after a perturbation.

| Perturbation | Pretrained 3B retained | Fine-tuned 3B retained |
|---|---:|---:|
| +3 tables | 92.4% | 97.6% |
| +5 tables | 92.1% | 96.7% |
| +10 tables | 90.3% | 96.5% |
| Renamed tables | 81.4% | 88.3% |

So why is its net drop with renaming larger? Across all questions, renaming made the pretrained 3B lose 123 correct answers and recover 93 wrong ones. The fine-tuned model lost slightly fewer, 118, but recovered only 46. It also had fewer wrong answers that could be recovered in the first place.

This analysis is exploratory. The 538 questions may well be easier for the fine-tuned model than for the original one.

### 5.4 Efficiency

![Scatter plot of execution accuracy against median latency on clean schemas, with the cost per 1,000 correct queries for each model](results/figures/inference_efficiency.svg)

On clean schemas the fine-tuned model comes out ahead on all three measures, and it stayed the fastest and cheapest per correct query in every other condition. I think the speed mainly comes from its shorter answers, since merging the adapter keeps the same architecture as the original 3B.

Latency was measured on an NVIDIA A40 in BF16, one request at a time. Costs assume 0.59 USD per hour and cover generation only, not training, model loading, storage or idle time.

## 6. Statistical analysis

The 1,034 development questions are not independent. Questions about the same database share a schema, so a model that struggles with it may get many of them wrong together.

I therefore used a paired database-level bootstrap. I drew the 20 databases with replacement 10,000 times, keeping all the questions of each drawn database, and used the same draw for every model and condition. Accuracy is weighted by question, distractor results are averaged over the three seeds, and the intervals are 95% percentile intervals.

![Four panels with confidence intervals comparing Ministral 3B LoRA with Ministral 3B and 8B, for accuracy differences and for differences in accuracy drop](results/figures/bootstrap_comparison.svg)

| Comparison (fine-tuned minus pretrained 3B or 8B) | Points | 95% interval |
|---|---:|---:|
| Clean accuracy, against 3B | +19.0 | [13.9, 24.5] |
| Clean accuracy, against 8B | +7.4 | [2.0, 13.0] |
| Accuracy drop with +10 tables, against 3B | −0.13 | [−2.73, 2.62] |
| Accuracy drop with renamed tables, against 3B | +4.06 | [−0.41, 8.92] |

The clean accuracy gains are clear. For the drops, a positive number means the fine-tuned model lost more. My main robustness comparison, with ten extra tables, includes zero, so there is no clear difference, although this does not prove the two are equally robust. The renaming result points towards a larger drop, but also includes zero.

The [statistical analysis notebook](notebooks/15_statistical_analysis.ipynb) has the method, all the intervals and a check that removes one database at a time.

## 7. Conclusions and limitations

**Can a fine-tuned 3B model outperform a pretrained 8B model?** In this experiment, yes. It had higher accuracy on clean and distractor schemas, with lower latency and cost per correct answer. With renamed tables its observed accuracy was still higher, but not clearly so.

**How does fine-tuning affect robustness?** I found no clear penalty under random distractors. It may have made the model more sensitive to table renaming, but the comparison with the original 3B is statistically inconclusive.

The main limitations are:

- I used one dataset, one model family and a single fine-tuning run.
- The 8B model was not fine-tuned.
- There are only 20 development databases, so the intervals are approximate.
- Random distractors may be much easier to ignore than tables with similar names or meanings.
- Names like `t1` and `t2` look like the aliases often used in SQL, which may confuse the models.
- Executing on a single database cannot prove that two queries are equivalent.
- Spider is public, so the models may have seen it during pretraining.
- Latency and cost depend on the hardware, and latency was measured only once.

## 8. Repository structure

```text
schema-shift/
├── data/
│   ├── splits/                  # database IDs of my training and validation splits
│   └── processed/robustness/    # prepared schemas for the final experiments
├── notebooks/                   # the 15 notebooks, in order
├── scripts/
│   ├── run_robustness.py        # final inference run
│   └── generate_figures.py      # the charts in this README
├── src/schema_shift/            # shared code: data, prompts, inference, training, evaluation
└── results/
    ├── predictions/             # generated SQL
    ├── evaluated/               # scored robustness predictions
    ├── metrics/                 # summary tables and experiment settings
    ├── figures/
    └── logs/
```

<details>
<summary><b>Phase 1: Dataset preparation and baselines (notebooks 01 to 07)</b></summary>

| Notebook | Purpose |
|---|---|
| [01_exploration](notebooks/01_exploration.ipynb) | Explores the Spider training data. |
| [02_data_preparation](notebooks/02_data_preparation.ipynb) | Splits the training data by database. |
| [03_prompt_construction](notebooks/03_prompt_construction.ipynb) | Defines the prompt and measures its length. |
| [04_schema_perturbations](notebooks/04_schema_perturbations.ipynb) | Builds and inspects the two perturbations. |
| [05_sql_evaluation](notebooks/05_sql_evaluation.ipynb) | Builds and checks the execution accuracy metric. |
| [06_baseline_inference](notebooks/06_baseline_inference.ipynb) | Generates SQL with the pretrained 3B and 8B. |
| [07_baseline_evaluation](notebooks/07_baseline_evaluation.ipynb) | Scores the baselines and analyses their errors. |

</details>

<details>
<summary><b>Phase 2: LoRA fine-tuning and evaluation (notebooks 08 to 11)</b></summary>

| Notebook | Purpose |
|---|---|
| [08_finetuning_preparation](notebooks/08_finetuning_preparation.ipynb) | Prepares and checks the training examples. |
| [09_lora_finetuning](notebooks/09_lora_finetuning.ipynb) | Fine-tunes Ministral 3B with LoRA. |
| [10_lora_inference](notebooks/10_lora_inference.ipynb) | Generates validation SQL with both checkpoints. |
| [11_lora_evaluation](notebooks/11_lora_evaluation.ipynb) | Compares the checkpoints and selects one. |

</details>

<details>
<summary><b>Phase 3: Robustness experiments and statistical analysis (notebooks 12 to 15)</b></summary>

| Notebook | Purpose |
|---|---|
| [12_robustness_preparation](notebooks/12_robustness_preparation.ipynb) | Prepares the clean and perturbed development schemas. |
| [13_robustness_inference](notebooks/13_robustness_inference.ipynb) | Checks and summarises the final predictions. |
| [14_robustness_evaluation](notebooks/14_robustness_evaluation.ipynb) | Scores the predictions under each condition. |
| [15_statistical_analysis](notebooks/15_statistical_analysis.ipynb) | Estimates uncertainty and prediction stability. |

</details>

## 9. Running the project

You need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/hissein02/schema-shift.git
cd schema-shift
uv sync --locked
```

Then open the notebooks and select the project's `.venv` as the kernel, for example in VS Code. There are three levels of reproduction.

**Statistical analysis.** Notebooks 13 and 15 need no GPU, Spider download or model weights. They rebuild the inference summaries and the statistical analysis from the saved predictions and scores. I tested this in a clean environment on macOS, where the nine CSV files they regenerate were byte-identical to mine.

**SQL evaluation.** Download Spider from the [official website](https://yale-lily.github.io/spider) and extract it into `data/raw/spider/`, so that it contains `train_spider.json`, `train_others.json`, `dev.json`, `tables.json` and `database/`. Notebooks 07, 11 and 14 execute SQL on these databases. Running them again overwrites the saved results.

**Training and inference.** These need a GPU and download the model weights:

- Notebook 06 runs the baselines, notebook 09 trains the adapter and notebook 10 runs the two checkpoints.
- `scripts/run_robustness.py` runs the final experiments, using the inputs from notebook 12.

I trained on an H100 and ran inference on an A40. Notebook 10 and the script refuse other GPUs, to keep latencies comparable. The adapter is not in this repository, but you can download it from [Hugging Face](https://huggingface.co/hissein02/Ministral-3B-Text2SQL-LoRA) into the folder the robustness script expects:

```bash
uv run hf download hissein02/Ministral-3B-Text2SQL-LoRA adapter_model.safetensors adapter_config.json --local-dir checkpoints/ministral_3b_lora/checkpoint-488
```

The saved experiments are tied to this adapter by its file hash, so a newly trained one will not be accepted in its place.

To regenerate the charts from the saved CSV files:

```bash
uv run python scripts/generate_figures.py
```

## 10. References and licence

- Yu et al. (2018), [Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task](https://aclanthology.org/D18-1425/), and the [Spider website](https://yale-lily.github.io/spider)
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Model cards: [Ministral 3B](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) and [Ministral 8B](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
- My adapter: [Ministral-3B-Text2SQL-LoRA](https://huggingface.co/hissein02/Ministral-3B-Text2SQL-LoRA)
- Hugging Face [Transformers](https://huggingface.co/docs/transformers) and [PEFT](https://huggingface.co/docs/peft)

My own code is under the [MIT licence](LICENSE). Material derived from Spider stays under CC BY-SA 4.0, as explained in the [data licence](DATA_LICENSE.md).

Author: Hissein Doudou
