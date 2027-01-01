"""Schema perturbations used during evaluation: distractor tables and neutral table names."""

import random
from copy import deepcopy


def select_distractors(schema: dict, train_schemas: dict, seed: int) -> list[dict]:
    """Select 10 tables from different training databases, in sampled order."""
    rng = random.Random(f"{seed}-{schema['db_id']}")

    source_dbs = sorted(train_schemas)
    rng.shuffle(source_dbs)

    used_names = {t.lower() for t in schema["table_names_original"]}
    distractors = []

    for source_id in source_dbs:
        source = train_schemas[source_id]

        # tables whose name is not already used
        options = [i for i, t in enumerate(source["table_names_original"]) if t.lower() not in used_names]
        if not options:
            continue
        t = rng.choice(options)

        columns = []
        for j, (table_id, name) in enumerate(source["column_names_original"]):
            if table_id == t:
                columns.append({
                    "name": name,
                    "readable": source["column_names"][j][1],
                    "type": source["column_types"][j],
                    "pk": j in source["primary_keys"],
                })

        table_name = source["table_names_original"][t]
        distractors.append({"source": source_id, "name": table_name,
                            "readable": source["table_names"][t], "columns": columns})
        used_names.add(table_name.lower())

        if len(distractors) == 10:
            break

    return distractors


def add_distractors(schema: dict, distractors: list[dict], n: int) -> dict:
    """Return a copy of the schema with the first n distractor tables appended."""
    new = deepcopy(schema)

    for d in distractors[:n]:
        new_t = len(new["table_names_original"])
        new["table_names"].append(d["readable"])
        new["table_names_original"].append(d["name"])

        for col in d["columns"]:
            new_j = len(new["column_names_original"])
            new["column_names_original"].append([new_t, col["name"]])
            new["column_names"].append([new_t, col["readable"]])
            new["column_types"].append(col["type"])
            if col["pk"]:
                new["primary_keys"].append(new_j)

    return new


def rename_tables(schema: dict) -> tuple[dict, dict]:
    """Rename tables to t1, t2, ... and return the new schema and the reverse mapping."""
    new = deepcopy(schema)
    mapping = {}

    for t, table in enumerate(schema["table_names_original"]):
        # SQLite's own tables (sqlite_sequence) can't be renamed
        if table.lower().startswith("sqlite_"):
            continue
        new_name = f"t{t + 1}"
        new["table_names_original"][t] = new_name
        new["table_names"][t] = new_name
        mapping[new_name] = table

    return new, mapping
