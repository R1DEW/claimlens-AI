import math
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import types
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env.local", override=True)

TARGET_DIM = 768


def pick_embed_model(client: genai.Client) -> str:
    env_model = os.environ.get("GEMINI_EMBED_MODEL", "").strip()
    if env_model:
        return env_model

    candidates = []
    for m in client.models.list():
        name = m.name or ""
        actions = getattr(m, "supported_actions", None) or []
        if "embed" in name.lower() and (not actions or "embedContent" in actions):
            candidates.append(name)

    print("AVAILABLE_EMBED_MODELS:", candidates)
    if not candidates:
        raise RuntimeError("No embedding models found for this GEMINI_API_KEY.")

    for preferred in ("gemini-embedding-2", "gemini-embedding-001", "gemini-embedding"):
        for name in candidates:
            if preferred in name.lower():
                return name

    return candidates[0]


def to_vector_literal(values: list[float]) -> str:
    if len(values) != TARGET_DIM:
        raise ValueError(f"Expected {TARGET_DIM} dimensions, got {len(values)}")
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        raise ValueError("Received zero-norm embedding vector")
    return "[" + ",".join(f"{v / norm:.8f}" for v in values) + "]"


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "").strip()
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not database_url or not api_key:
        raise RuntimeError("DATABASE_URL and GEMINI_API_KEY must be set in .env.local")

    client = genai.Client(api_key=api_key)
    model_name = pick_embed_model(client)
    print("USING_MODEL:", model_name)

    with psycopg.connect(
        database_url,
        connect_timeout=10,
        prepare_threshold=None,
        row_factory=dict_row,
    ) as conn:
        rows = conn.execute(
            """
            SELECT chunk_id, policy_section, category, content
            FROM policy_chunks
            ORDER BY chunk_id
            """
        ).fetchall()

        if not rows:
            raise RuntimeError("No rows found in policy_chunks.")

        for row in rows:
            text = f"{row['policy_section']} ({row['category']}): {row['content']}"
            response = client.models.embed_content(
                model=model_name,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=TARGET_DIM,
                ),
            )

            embeddings = response.embeddings or []
            if len(embeddings) != 1:
                raise RuntimeError(
                    f"Expected 1 embedding for {row['chunk_id']}, got {len(embeddings)}"
                )

            emb_values = embeddings[0].values
            vec_literal = to_vector_literal(emb_values)
            conn.execute(
                """
                UPDATE policy_chunks
                SET embedding = %s::vector
                WHERE chunk_id = %s
                """,
                (vec_literal, row["chunk_id"]),
            )
            print(f"Embedded {row['chunk_id']} ({row['category']}) -> dim={len(emb_values)}")

        conn.commit()
        counts = conn.execute(
            "SELECT COUNT(*)::int AS total, COUNT(embedding)::int AS embedded FROM policy_chunks"
        ).fetchone()
        print(f"DONE: {counts['embedded']}/{counts['total']} rows embedded.")
        print(f"Add this line to .env.local and Vercel -> GEMINI_EMBED_MODEL={model_name}")


if __name__ == "__main__":
    main()