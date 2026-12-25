"""Schema formatting and prompt construction for text-to-SQL."""

SYSTEM_MESSAGE = """You are a text-to-SQL assistant.
Generate a valid SQLite query that answers the user's question
using the provided database schema.
Use only the tables and columns listed in the schema.
Return only the SQL query, without explanations or Markdown."""


def format_schema(schema: dict) -> str:
    """Format a Spider schema: one table per line, then the foreign keys."""
    tables = schema["table_names_original"]
    columns = schema["column_names_original"]
    types = schema["column_types"]

    lines = []
    for t, table in enumerate(tables):
        cols = []
        for i, (table_id, name) in enumerate(columns):
            if table_id == t:
                col = f"{name}: {types[i]}"
                if i in schema["primary_keys"]:
                    col += " PK"
                cols.append(col)
        lines.append(f"{table}({', '.join(cols)})")

    fks = []
    for a, b in schema["foreign_keys"]:
        fks.append(f"{tables[columns[a][0]]}.{columns[a][1]} -> {tables[columns[b][0]]}.{columns[b][1]}")

    if fks:
        lines += ["", "Foreign keys:"] + fks
    return "\n".join(lines)


def build_messages(schema: dict, question: str) -> list[dict]:
    """Return the system and user messages for one question (no reference SQL)."""
    user_message = f"Database schema:\n\n{format_schema(schema)}\n\nQuestion:\n{question}"
    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]
