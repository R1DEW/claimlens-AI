import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
POLICIES_PATH = ROOT / "backend" / "data" / "policies.json"
ENV_PATH = ROOT / ".env.local"


def main() -> None:
    load_dotenv(ENV_PATH)
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError(f"DATABASE_URL not found in {ENV_PATH}")

    policies = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    if not policies:
        raise ValueError(f"No policies found in {POLICIES_PATH}")

    upsert_sql = """
        INSERT INTO policy_chunks (chunk_id, policy_section, category, content)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (chunk_id) DO UPDATE SET
            policy_section = EXCLUDED.policy_section,
            category = EXCLUDED.category,
            content = EXCLUDED.content
    """
    records = [
        (p["chunk_id"], p["policy_section"], p["category"], p["content"])
        for p in policies
    ]

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.executemany(upsert_sql, records)
            total = cur.execute("SELECT COUNT(*) FROM policy_chunks").fetchone()[0]
            by_cat = cur.execute(
                "SELECT category, COUNT(*) FROM policy_chunks "
                "GROUP BY category ORDER BY category"
            ).fetchall()
            null_emb = cur.execute(
                "SELECT COUNT(*) FROM policy_chunks WHERE embedding IS NULL"
            ).fetchone()[0]

    print(f"Upserted {len(records)} policy chunks. Total in Neon: {total}")
    print(f"By category: {by_cat}")
    print(f"Pending embeddings (embedding IS NULL): {null_emb}")


if __name__ == "__main__":
    main()