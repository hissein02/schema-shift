"""Generate SQL with a Hugging Face model and save the predictions as JSONL."""

import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import model_info
from tqdm import tqdm
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from schema_shift.prompts import build_messages


def load_model(model_id: str, revision: str) -> tuple:
    """Load a Ministral checkpoint (a given commit) in bfloat16 on the GPU, with its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, fix_mistral_regex=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    return model, tokenizer


def generate_sql(model, tokenizer, messages: list[dict], max_new_tokens: int = 256,
                 context_budget: int = 4096) -> dict:
    """Greedy generation for one prompt. Latency only covers model.generate()."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

    if input_tokens + max_new_tokens > context_budget:
        raise ValueError(f"Prompt has {input_tokens} tokens and {max_new_tokens} are reserved for generation, "
                         f"which is over the context budget of {context_budget}")

    with torch.inference_mode():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - start

    new_tokens = output[0, input_tokens:]

    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    hit_limit = len(new_tokens) == max_new_tokens and not any(t in eos for t in new_tokens.tolist())

    return {
        "predicted_sql": tokenizer.decode(new_tokens, skip_special_tokens=True),
        "input_tokens": input_tokens,
        "output_tokens": len(new_tokens),  # includes the end-of-sequence token
        "latency_seconds": latency,
        "hit_token_limit": hit_limit,
    }


def info_path(output_path) -> Path:
    """Path of the metadata file that goes with a predictions file."""
    output_path = Path(output_path)
    return output_path.with_name(output_path.stem + "_info.json")


def read_saved(output_path) -> list[dict]:
    """Read the saved predictions. An incomplete last line is removed, a complete one gets its newline."""
    output_path = Path(output_path)
    if not output_path.exists():
        return []

    head, newline, last = output_path.read_bytes().rpartition(b"\n")  # last = text after the final newline
    lines = head.split(b"\n") if newline else []

    records = []
    for i, line in enumerate(lines, 1):
        try:
            records.append(json.loads(line))
        except ValueError:
            raise ValueError(f"{output_path} has a malformed record on line {i}")

    if last:
        try:
            records.append(json.loads(last))
            with open(output_path, "ab") as f:
                f.write(b"\n")
        except ValueError:  # the run was interrupted while writing this record
            with open(output_path, "r+b") as f:
                f.truncate(len(head) + len(newline))

    return records


def get_revision(model_id: str, output_path) -> str:
    """Revision of an experiment: the saved one when it is resumed, otherwise the latest commit of the model."""
    path = info_path(output_path)
    if path.exists():
        saved = json.load(open(path))
        if saved["model"] == model_id:
            return saved["revision"]
    return model_info(model_id).sha


def check_experiment(info: dict, output_path) -> None:
    """Save the metadata of a new experiment, or check that a resumed one uses the same settings.

    For a LoRA experiment, the adapter_* keys (checkpoint, step, hash...) are compared too.
    """
    path = info_path(output_path)

    if not read_saved(output_path):
        json.dump(info, open(path, "w"), indent=1)
        return

    if not path.exists():
        raise ValueError(f"{output_path} has predictions but {path} is missing")

    saved = json.load(open(path))
    keys = ["model", "revision", "gpu", "precision", "decoding", "batch_size",
            "max_new_tokens", "context_budget", "condition"]
    keys += sorted(k for k in set(saved) | set(info) if k.startswith("adapter_"))  # only LoRA experiments have them
    for key in keys:
        if saved.get(key) != info.get(key):
            raise ValueError(f"Can't resume {output_path}: {key} was {saved.get(key)!r}, now it is {info.get(key)!r}")


def run_inference(model, tokenizer, df: pd.DataFrame, schemas: dict, model_id: str, output_path: str,
                  condition: str = "clean", max_new_tokens: int = 256, context_budget: int = 4096) -> None:
    """Predict every example of df and append each prediction to a JSONL file. Resumes if the file exists."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ids = [r["example_id"] for r in read_saved(output_path)
           if r["model"] == model_id and r["condition"] == condition]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        raise ValueError(f"{output_path} has duplicate example IDs: {duplicates}")

    todo = df[~df.index.isin(set(ids))]

    with open(output_path, "a") as f:
        for example_id, row in tqdm(todo.iterrows(), total=len(todo)):
            messages = build_messages(schemas[row["db_id"]], row["question"])
            result = generate_sql(model, tokenizer, messages, max_new_tokens, context_budget)

            record = {
                "example_id": int(example_id),
                "db_id": row["db_id"],
                "model": model_id,
                "condition": condition,
                "question": row["question"],
                "reference_sql": row["query"],
                **result,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
