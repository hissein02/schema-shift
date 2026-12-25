"""Generate SQL with a Hugging Face model and save the predictions as JSONL."""

import json
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from schema_shift.prompts import build_messages


def load_model(model_id: str) -> tuple:
    """Load a Ministral checkpoint in bfloat16 on the GPU, with its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, fix_mistral_regex=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model, tokenizer


def generate_sql(model, tokenizer, messages: list[dict], max_new_tokens: int = 256) -> dict:
    """Greedy generation for one prompt. Latency only covers model.generate()."""
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    input_tokens = inputs["input_ids"].shape[1]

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


def run_inference(model, tokenizer, df: pd.DataFrame, schemas: dict, model_id: str,
                  output_path: str, condition: str = "clean", max_new_tokens: int = 256) -> None:
    """Predict every example of df and append each prediction to a JSONL file. Resumes if the file exists."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if output_path.exists():
        for line in open(output_path):
            record = json.loads(line)
            if record["model"] == model_id and record["condition"] == condition:
                done.add(record["example_id"])

    todo = df[~df.index.isin(done)]

    with open(output_path, "a") as f:
        for example_id, row in tqdm(todo.iterrows(), total=len(todo)):
            messages = build_messages(schemas[row["db_id"]], row["question"])
            result = generate_sql(model, tokenizer, messages, max_new_tokens)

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
