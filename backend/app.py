import logging
import os
from pathlib import Path
from typing import Optional

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env.local")

logger = logging.getLogger("claimlens")

app = FastAPI(
    title="ClaimLens AI API",
    version="0.1.0",
    docs_url="/svc/api/docs",
    openapi_url="/svc/api/openapi.json",
)


def get_conn() -> psycopg.Connection:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured in the server environment.",
        )
    try:
        return psycopg.connect(
            database_url,
            connect_timeout=10,
            prepare_threshold=None,
            row_factory=dict_row,
        )
    except psycopg.Error as exc:
        logger.exception("Database connection failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Unable to connect to PostgreSQL database.",
        ) from exc


@app.get("/svc/api/health")
def health_check() -> dict:
    with get_conn() as conn:
        db_row = conn.execute("SELECT current_database() AS db_name").fetchone()
        ext_row = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        policy_stats = conn.execute(
            """
            SELECT
                COUNT(*)::int AS policy_count,
                COUNT(*) FILTER (WHERE embedding IS NULL)::int AS pending_embeddings
            FROM policy_chunks
            """
        ).fetchone()
        claim_stats = conn.execute(
            "SELECT COUNT(*)::int AS claims_count FROM claims"
        ).fetchone()

    return {
        "status": "ok",
        "database": db_row["db_name"] if db_row else None,
        "pgvector_version": ext_row["extversion"] if ext_row else None,
        "policy_count": policy_stats["policy_count"] if policy_stats else 0,
        "pending_embeddings": policy_stats["pending_embeddings"] if policy_stats else 0,
        "claims_count": claim_stats["claims_count"] if claim_stats else 0,
    }


@app.get("/svc/api/policies")
def list_policies(category: Optional[str] = Query(default=None)) -> dict:
    with get_conn() as conn:
        if category:
            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    policy_section,
                    category,
                    content,
                    (embedding IS NOT NULL) AS has_embedding
                FROM policy_chunks
                WHERE category = %s
                ORDER BY chunk_id
                """,
                (category,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    policy_section,
                    category,
                    content,
                    (embedding IS NOT NULL) AS has_embedding
                FROM policy_chunks
                ORDER BY chunk_id
                """
            ).fetchall()

    return {"count": len(rows), "items": rows}