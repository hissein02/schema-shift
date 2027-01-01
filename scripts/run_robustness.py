"""Run the final robustness inference: 3 models x 11 schema variants on the Spider development split.

The prepared inputs come from notebook 12. Running the same command again continues where it stopped.
Generated SQL is only saved, it is executed and scored later in notebook 14.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import peft
import torch
import transformers
from peft import PeftModel

from schema_shift.inference import (check_experiment, generate_sql, info_path, load_model, read_saved,
                                    run_inference)
from schema_shift.prompts import build_messages

# inference settings, the same as in notebooks 06 and 10
GPU = "NVIDIA A40"
PRECISION = "bfloat16"
DECODING = "greedy"          # generate_sql uses do_sample=False
BATCH_SIZE = 1
MAX_NEW_TOKENS = 256
CONTEXT_BUDGET = 4096
WARMUP_REQUESTS = 5

MODELS = {"ministral_3b": "Ministral 3B", "ministral_3b_lora": "Ministral 3B LoRA", "ministral_8b": "Ministral 8B"}

CONDITIONS = (["clean"]
              + [f"distractors_{n}_seed{seed}" for n in [3, 5, 10] for seed in [42, 123, 456]]
              + ["renamed_tables"])

SMOKE_CONDITIONS = ["clean", "distractors_10_seed42", "renamed_tables"]
SMOKE_EXAMPLES = 2

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "robustness"
OUTPUT_DIR = ROOT / "results" / "predictions" / "robustness"
SMOKE_DIR = ROOT / "data" / "processed" / "robustness_smoke_test"   # not tracked by Git
BASELINE_DIR = ROOT / "results" / "predictions"
SELECTED_CHECKPOINT = ROOT / "results" / "metrics" / "selected_checkpoint.json"
ADAPTERS_DIR = ROOT / "checkpoints" / "ministral_3b_lora"

RECORD_KEYS = {"example_id", "db_id", "model", "condition", "question", "reference_sql", "predicted_sql",
               "input_tokens", "output_tokens", "latency_seconds", "hit_token_limit"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs():
    """The development examples, one schema dictionary per condition and the file fingerprints."""
    df = pd.DataFrame(json.load(open(DATA_DIR / "dev_examples.json"))).set_index("example_id")
    assert len(df) == 1034 and df.index.is_unique, "expected 1,034 unique development examples"
    assert df["db_id"].nunique() == 20, "expected 20 development databases"

    schemas, hashes = {}, {}
    for condition in CONDITIONS:
        path = DATA_DIR / f"{condition}.json"
        schemas[condition] = json.load(open(path))
        hashes[condition] = file_hash(path)
        assert set(schemas[condition]) == set(df["db_id"]), f"{path.name} doesn't cover the development databases"

    return df, schemas, hashes, file_hash(DATA_DIR / "dev_examples.json")


def load_model_settings():
    """Pinned model revisions from the baseline metadata, and the selected adapter."""
    baseline = {key: json.load(open(BASELINE_DIR / f"{key}_validation_info.json"))
                for key in ["ministral_3b", "ministral_8b"]}

    settings = {"precision": PRECISION, "decoding": DECODING, "batch_size": BATCH_SIZE,
                "max_new_tokens": MAX_NEW_TOKENS, "context_budget": CONTEXT_BUDGET,
                "warmup_requests": WARMUP_REQUESTS, "gpu": GPU}
    for key, info in baseline.items():
        for name, value in settings.items():
            assert info[name] == value, f"{name} is {value} here but {info[name]} in the {key} baseline"

    selected = json.load(open(SELECTED_CHECKPOINT))
    base = baseline["ministral_3b"]
    assert (selected["base_model"], selected["base_model_revision"]) == (base["model"], base["revision"])

    models = {key: {"model": info["model"], "revision": info["revision"]} for key, info in baseline.items()}
    models["ministral_3b_lora"] = {
        **models["ministral_3b"],
        "adapter_checkpoint": selected["selected_checkpoint"],
        "adapter_epoch": selected["epoch"],
        "adapter_step": selected["optimiser_update"],
        "adapter_sha256": selected["adapter_sha256"],
        "adapter_merged": True,
    }
    return models, baseline["ministral_3b"]


def experiment_info(key, condition, models, examples_hash, schemas_hash):
    """Metadata saved next to the predictions of one model and condition."""
    distractors, seed = None, None
    if condition.startswith("distractors"):
        distractors = int(condition.split("_")[1])
        seed = int(condition.split("seed")[1])

    return {
        **models[key],
        "model_label": MODELS[key],
        "condition": condition,
        "distractor_tables": distractors,
        "distractor_seed": seed,
        "gpu": torch.cuda.get_device_name(0),
        "precision": PRECISION,
        "decoding": DECODING,
        "do_sample": False,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "context_budget": CONTEXT_BUDGET,
        "warmup_requests": WARMUP_REQUESTS,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "input_examples_sha256": examples_hash,
        "input_schemas_sha256": schemas_hash,
    }


def completed_ids(info, path, df):
    """Check the saved predictions of one experiment and return their example IDs."""
    records = read_saved(path)   # also repairs an incomplete last line
    if not records:
        return set()

    if not info_path(path).exists():
        raise ValueError(f"{path} has predictions but no metadata file")
    saved = json.load(open(info_path(path)))
    different = sorted(k for k in set(saved) | set(info) if saved.get(k) != info.get(k))
    if different:
        details = ", ".join(f"{k}: saved {saved.get(k)!r}, now {info.get(k)!r}" for k in different)
        raise ValueError(f"{path} was made with different settings ({details})")

    ids = set()
    for record in records:
        i = record.get("example_id")
        if set(record) != RECORD_KEYS:
            raise ValueError(f"{path}: example {i} has missing or extra fields")
        if i not in df.index:
            raise ValueError(f"{path}: unexpected example ID {i}")
        if i in ids:
            raise ValueError(f"{path}: duplicate example ID {i}")
        row = df.loc[i]
        expected = (info["model"], info["condition"], row["db_id"], row["question"], row["query"])
        if tuple(record[k] for k in ["model", "condition", "db_id", "question", "reference_sql"]) != expected:
            raise ValueError(f"{path}: example {i} doesn't belong to this experiment")
        ids.add(i)
    return ids


def check_adapter(adapter):
    """Check the adapter files before any model is loaded."""
    path = ADAPTERS_DIR / adapter["adapter_checkpoint"]
    if file_hash(path / "adapter_model.safetensors") != adapter["adapter_sha256"]:
        raise ValueError(f"{path} is not the selected adapter (different SHA-256)")
    config = json.load(open(path / "adapter_config.json"))
    if config["base_model_name_or_path"] != adapter["model"]:
        raise ValueError(f"{path} was trained on {config['base_model_name_or_path']}")


def load(key, models):
    """Load one model. The LoRA adapter is merged into a fresh copy of the 3B, as in notebook 10."""
    settings = models[key]
    model, tokenizer = load_model(settings["model"], settings["revision"])

    if key == "ministral_3b_lora":
        model = PeftModel.from_pretrained(model, ADAPTERS_DIR / settings["adapter_checkpoint"])
        model = model.merge_and_unload(safe_merge=True)
        model.eval()
        if any(isinstance(m, peft.tuners.lora.LoraLayer) for m in model.modules()):
            raise RuntimeError("LoRA modules are still there after the merge")

    dtypes = {p.dtype for p in model.parameters()}
    if model.training or dtypes != {torch.bfloat16}:
        raise RuntimeError(f"{MODELS[key]} should be in evaluation mode and BF16, found {dtypes}")
    return model, tokenizer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Robustness inference on the Spider development split")
    parser.add_argument("--model", choices=list(MODELS), help="run only this model")
    parser.add_argument("--condition", choices=CONDITIONS, help="run only this experimental variant")
    parser.add_argument("--smoke-test", action="store_true", help="2 examples per experiment, saved separately")
    args = parser.parse_args(argv)

    df, schemas, schema_hashes, examples_hash = load_inputs()
    models, baseline = load_model_settings()

    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != GPU:
        raise SystemExit(f"This benchmark needs an {GPU}, like the earlier experiments")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This GPU does not support BF16")

    versions = {"pytorch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda}
    print("PyTorch:", versions["pytorch"], "| Transformers:", versions["transformers"],
          "| CUDA:", versions["cuda"], "| PEFT:", peft.__version__)
    for name, value in versions.items():
        if value != baseline[name]:
            print(f"WARNING: {name} is {value}, the baselines used {baseline[name]}")

    keys = [args.model] if args.model else list(MODELS)
    conditions = [args.condition] if args.condition else (SMOKE_CONDITIONS if args.smoke_test else CONDITIONS)
    output_dir = SMOKE_DIR if args.smoke_test else OUTPUT_DIR
    target = df.head(SMOKE_EXAMPLES) if args.smoke_test else df

    experiments = [(key, condition) for key in keys for condition in conditions]
    paths = {(key, c): output_dir / key / f"{c}.jsonl" for key, c in experiments}
    infos = {(key, c): experiment_info(key, c, models, examples_hash, schema_hashes[c]) for key, c in experiments}

    if args.smoke_test:   # a smoke test always starts again
        for path in paths.values():
            path.unlink(missing_ok=True)
            info_path(path).unlink(missing_ok=True)

    # check everything that is already saved before loading a model
    done = {e: completed_ids(infos[e], paths[e], target) for e in experiments}

    if any(key == "ministral_3b_lora" and len(done[(key, c)]) < len(target) for key, c in experiments):
        check_adapter(models["ministral_3b_lora"])

    for key in keys:
        pending = [(k, c) for k, c in experiments if k == key and len(done[(k, c)]) < len(target)]
        if not pending:
            print(f"{MODELS[key]}: all experiments are complete, model not loaded", flush=True)
            continue

        print(f"\nLoading {MODELS[key]}", flush=True)
        model, tokenizer = load(key, models)

        for experiment in pending:
            condition = experiment[1]
            path = paths[experiment]
            print(f"\n[{experiments.index(experiment) + 1}/{len(experiments)}] {MODELS[key]} | {condition}")
            print(f"Completed: {len(done[experiment])}/{len(target)}")
            print(f"Remaining: {len(target) - len(done[experiment])}", flush=True)

            start = time.time()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                check_experiment(infos[experiment], path)

                for _, row in df.head(WARMUP_REQUESTS).iterrows():   # not saved
                    messages = build_messages(schemas[condition][row["db_id"]], row["question"])
                    generate_sql(model, tokenizer, messages, MAX_NEW_TOKENS, CONTEXT_BUDGET)

                run_inference(model, tokenizer, target, schemas[condition], models[key]["model"], path,
                              condition=condition, max_new_tokens=MAX_NEW_TOKENS, context_budget=CONTEXT_BUDGET)

                done[experiment] = completed_ids(infos[experiment], path, target)
                assert len(done[experiment]) == len(target), "some predictions are missing"
            except Exception:
                print(f"\nFAILED: {MODELS[key]} | {condition}. The saved predictions are kept in {path}", flush=True)
                raise

            print(f"Saved predictions: {len(done[experiment])}")
            print(f"Elapsed time: {(time.time() - start) / 60:.1f} min")
            print(f"Output: {path}", flush=True)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    complete = sum(len(done[e]) == len(target) for e in experiments)
    print(f"\nComplete experiments: {complete}/{len(experiments)}")
    print(f"Remaining experiments: {len(experiments) - complete}")
    print(f"Saved predictions: {sum(len(x) for x in done.values())}/{len(experiments) * len(target)}")
    if args.smoke_test:
        print(f"Smoke test passed. Outputs are in {output_dir}, separate from the benchmark.", flush=True)


if __name__ == "__main__":
    main()
