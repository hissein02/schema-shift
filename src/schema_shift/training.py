"""Prepare Spider examples for supervised fine-tuning: tokenization, loss masking and dynamic padding."""

import pandas as pd
from transformers import DataCollatorForSeq2Seq

from schema_shift.prompts import build_messages


def prepare_example(schema: dict, question: str, reference_sql: str, tokenizer) -> dict:
    """Tokenize one training conversation. Only the reference SQL and the end token have labels."""
    messages = build_messages(schema, question)
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": reference_sql}], return_dict=True
    )

    n = len(prompt["input_ids"])
    if full["input_ids"][:n] != prompt["input_ids"]:
        raise ValueError("The prompt is not the start of the training sequence")

    # -100 is ignored by the loss. The model shifts the labels itself.
    labels = [-100] * n + full["input_ids"][n:]
    return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}


def prepare_dataset(df: pd.DataFrame, schemas: dict, tokenizer) -> list[dict]:
    """Prepare every example of a split (columns db_id, question and query)."""
    return [prepare_example(schemas[db_id], question, sql, tokenizer)
            for db_id, question, sql in zip(df["db_id"], df["question"], df["query"])]


def get_data_collator(tokenizer) -> DataCollatorForSeq2Seq:
    """Pad each batch to its longest sequence, on the right. Padded labels are -100."""
    tokenizer.padding_side = "right"
    return DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, return_tensors="pt")
