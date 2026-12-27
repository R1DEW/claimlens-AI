import json
import logging
import math
import os
from pathlib import Path
from typing import Optional

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from psycopg import errors as pg_errors
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env.local")

TARGET_DIM = 768
DEFAULT_EMBED_MODEL = "models/gemini-embedding-2"
MODEL_PATH = ROOT / "backend" / "models" / "claim_risk.onnx"
META_PATH = ROOT / "backend" / "models" / "model_meta.json"

SORT_SQL = {
    "risk_desc": "risk_score DESC NULLS LAST, claim_id ASC",
    "risk_asc": "risk_score ASC NULLS LAST, claim_id ASC",
    "amount_desc": "claim_amount_inr DESC, claim_id ASC",
    "newest": "created_at DESC, claim_id ASC",
}

ALLOWED_OVERRIDE_DECISIONS = {
    "AUTO_APPROVE",
    "MANUAL_REVIEW",
    "REJECT",
}

logger = logging.getLogger("claimlens")

_onnx_session = None
_onnx_prob_output: Optional[str] = None
_model_meta: Optional[dict] = None

app = FastAPI(
    title="ClaimLens AI API",
    version="1.0.0",
    docs_url="/svc/api/docs",
    openapi_url="/svc/api/openapi.json",
)


class ScoreRequest(BaseModel):
    claim_amount_inr: float = Field(..., gt=0, le=10_000_000)
    days_since_delivery: int = Field(..., ge=0, le=365)
    prior_claims_count: int = Field(..., ge=0, le=100)
    category: str = Field(..., min_length=1, max_length=64)
    claim_reason: str = Field(..., min_length=1, max_length=64)
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


class OverrideRequest(BaseModel):
    override_decision: str = Field(..., min_length=1, max_length=32)
    reason_code: str = Field(..., min_length=1, max_length=64)
    reviewer_note: Optional[str] = Field(default=None, max_length=500)


def get_conn() -> psycopg.Connection:
    database_url = os.environ.get("DATABASE_URL", "").strip()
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


def get_embed_model() -> str:
    return os.environ.get("GEMINI_EMBED_MODEL", "").strip() or DEFAULT_EMBED_MODEL


def get_model_meta() -> dict:
    global _model_meta
    if _model_meta is None:
        if not META_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model metadata file not found on server.",
            )
        _model_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return _model_meta


def get_onnx_runtime():
    global _onnx_session, _onnx_prob_output
    if _onnx_session is None or _onnx_prob_output is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="ONNX risk model file not found on server.",
            )
        import onnxruntime as ort

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        _onnx_session = ort.InferenceSession(
            str(MODEL_PATH),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        _onnx_prob_output = _onnx_session.get_outputs()[1].name
    return _onnx_session, _onnx_prob_output


def embed_query(text: str) -> tuple[str, str]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_name = get_embed_model()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in the server environment.",
        )

    from google import genai
    from google.genai import types
    from google.genai.errors import APIError

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.embed_content(
            model=model_name,
            contents=text,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=TARGET_DIM,
            ),
        )
    except APIError as exc:
        code = getattr(exc, "code", None)
        logger.exception("Gemini embedding failed: %s", code)
        if code == 401:
            raise HTTPException(
                status_code=502,
                detail="Gemini API key rejected (HTTP 401). Update GEMINI_API_KEY in Vercel and redeploy.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"Embedding service request failed (HTTP {code or 'error'}).",
        ) from exc

    if not response.embeddings:
        raise HTTPException(status_code=502, detail="No embedding returned by Gemini.")

    values = response.embeddings[0].values
    if len(values) != TARGET_DIM:
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected embedding dimension: {len(values)}.",
        )

    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0:
        raise HTTPException(
            status_code=502,
            detail="Received invalid zero-norm embedding vector.",
        )

    vec_literal = "[" + ",".join(f"{v / norm:.8f}" for v in values) + "]"
    return vec_literal, model_name


def risk_band(score: float) -> str:
    if score >= 0.70:
        return "HIGH"
    if score >= 0.35:
        return "MEDIUM"
    return "LOW"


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
            """
            SELECT
                COUNT(*)::int AS claims_count,
                COUNT(risk_score)::int AS scored_claims_count
            FROM claims
            """
        ).fetchone()
        override_stats = conn.execute(
            "SELECT COUNT(*)::int AS overrides_count FROM claim_overrides"
        ).fetchone()

    return {
        "status": "ok",
        "database": db_row["db_name"] if db_row else None,
        "pgvector_version": ext_row["extversion"] if ext_row else None,
        "policy_count": policy_stats["policy_count"] if policy_stats else 0,
        "pending_embeddings": policy_stats["pending_embeddings"] if policy_stats else 0,
        "claims_count": claim_stats["claims_count"] if claim_stats else 0,
        "scored_claims_count": claim_stats["scored_claims_count"] if claim_stats else 0,
        "overrides_count": override_stats["overrides_count"] if override_stats else 0,
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "embed_model": get_embed_model(),
        "model_ready": MODEL_PATH.exists() and META_PATH.exists(),
    }


@app.get("/svc/api/model/info")
def model_info() -> dict:
    meta = get_model_meta()
    return {**meta, "onnx_file_present": MODEL_PATH.exists()}


@app.post("/svc/api/score")
def score_claim(payload: ScoreRequest) -> dict:
    category = payload.category.strip()
    claim_reason = payload.claim_reason.strip()
    if not category or not claim_reason:
        raise HTTPException(
            status_code=400,
            detail="Category and claim_reason cannot be empty.",
        )

    import numpy as np

    session, prob_output_name = get_onnx_runtime()
    meta = get_model_meta()

    inputs = {
        "claim_amount_inr": np.array([[payload.claim_amount_inr]], dtype=np.float32),
        "days_since_delivery": np.array([[float(payload.days_since_delivery)]], dtype=np.float32),
        "prior_claims_count": np.array([[float(payload.prior_claims_count)]], dtype=np.float32),
        "category": np.array([[category]], dtype=object),
        "claim_reason": np.array([[claim_reason]], dtype=object),
    }

    raw_out = session.run([prob_output_name], inputs)[0]
    if isinstance(raw_out, list):
        score = float(raw_out[0][1])
    else:
        arr = np.asarray(raw_out, dtype=np.float32)
        score = float(arr[0, 1]) if arr.ndim == 2 and arr.shape[1] >= 2 else float(arr.reshape(-1)[0])

    score = round(min(max(score, 0.0), 1.0), 4)
    action = "MANUAL_REVIEW" if score >= payload.threshold else "AUTO_APPROVE"

    return {
        "model_name": meta.get("model_name"),
        "onnx_size_kb": meta.get("onnx_size_kb"),
        "risk_score": score,
        "risk_band": risk_band(score),
        "threshold": payload.threshold,
        "recommended_action": action,
        "is_synthetic_model": bool(meta.get("is_synthetic", True)),
        "known_category": category in meta.get("categories", []),
        "known_reason": claim_reason in meta.get("claim_reasons", []),
    }


@app.get("/svc/api/claims")
def list_claims(
    limit: int = Query(default=20, ge=1, le=400),
    sort: str = Query(default="risk_desc"),
    category: Optional[str] = Query(default=None),
    decision: Optional[str] = Query(default=None),
    min_risk: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    duplicates_only: bool = Query(default=False),
) -> dict:
    order_by = SORT_SQL.get(sort)
    if not order_by:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sort value. Allowed: {sorted(SORT_SQL.keys())}",
        )

    conditions = []
    params: list = []
    if category:
        conditions.append("category = %s")
        params.append(category)
    if decision:
        conditions.append("decision = %s")
        params.append(decision)
    if min_risk is not None:
        conditions.append("risk_score >= %s")
        params.append(min_risk)
    if duplicates_only:
        conditions.append("duplicate_group_size > 1")

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    params.append(limit)

    with get_conn() as conn:
        summary = conn.execute(
            """
            WITH enriched AS (
                SELECT
                    risk_score,
                    image_sha256,
                    CASE
                        WHEN image_sha256 IS NOT NULL
                        THEN COUNT(*) OVER (PARTITION BY image_sha256)::int
                        ELSE 0
                    END AS dup_size
                FROM claims
            )
            SELECT
                COUNT(*)::int AS total_claims,
                COUNT(risk_score)::int AS scored_claims,
                ROUND(AVG(risk_score)::numeric, 4)::float AS avg_risk_score,
                COUNT(*) FILTER (WHERE dup_size > 1)::int AS duplicate_rows,
                COUNT(DISTINCT image_sha256) FILTER (WHERE dup_size > 1)::int AS duplicate_groups
            FROM enriched
            """
        ).fetchone()

        total_overrides = conn.execute(
            "SELECT COUNT(*)::int AS cnt FROM claim_overrides"
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            WITH ov AS (
                SELECT claim_id, COUNT(*)::int AS override_count
                FROM claim_overrides
                GROUP BY claim_id
            ),
            enriched AS (
                SELECT
                    c.claim_id,
                    c.order_id,
                    c.customer_id,
                    c.category,
                    c.claim_reason,
                    c.claim_amount_inr::float AS claim_amount_inr,
                    c.days_since_delivery,
                    c.prior_claims_count,
                    c.image_path,
                    c.image_sha256,
                    ROUND(c.risk_score::numeric, 4)::float AS risk_score,
                    c.decision,
                    c.is_synthetic,
                    c.ground_truth_label,
                    c.created_at,
                    COALESCE(ov.override_count, 0)::int AS override_count,
                    CASE
                        WHEN c.image_sha256 IS NOT NULL
                        THEN COUNT(*) OVER (PARTITION BY c.image_sha256)::int
                        ELSE 0
                    END AS duplicate_group_size
                FROM claims c
                LEFT JOIN ov ON ov.claim_id = c.claim_id
            )
            SELECT
                claim_id,
                order_id,
                customer_id,
                category,
                claim_reason,
                claim_amount_inr,
                days_since_delivery,
                prior_claims_count,
                image_path,
                image_sha256,
                risk_score,
                decision,
                is_synthetic,
                ground_truth_label,
                override_count,
                duplicate_group_size
            FROM enriched
            {where_sql}
            ORDER BY {order_by}
            LIMIT %s
            """,
            tuple(params),
        ).fetchall()

    return {
        "count": len(rows),
        "sort": sort,
        "summary": {**(summary or {}), "total_overrides": total_overrides},
        "items": rows,
    }


@app.post("/svc/api/claims/{claim_id}/override")
def create_override(claim_id: str, payload: OverrideRequest) -> dict:
    clean_id = claim_id.strip()
    new_decision = payload.override_decision.strip().upper()
    reason_code = payload.reason_code.strip().upper()
    note = payload.reviewer_note.strip() if payload.reviewer_note else None
    note = note or None

    if new_decision not in ALLOWED_OVERRIDE_DECISIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid override_decision. Allowed: {sorted(ALLOWED_OVERRIDE_DECISIONS)}",
        )
    if not reason_code:
        raise HTTPException(status_code=400, detail="reason_code cannot be empty.")

    with get_conn() as conn:
        try:
            row = conn.execute(
                "SELECT decision FROM claims WHERE claim_id = %s FOR UPDATE",
                (clean_id,),
            ).fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Claim '{clean_id}' not found.")

            original_decision = row["decision"]
            inserted = conn.execute(
                """
                INSERT INTO claim_overrides (
                    claim_id,
                    original_decision,
                    override_decision,
                    reason_code,
                    reviewer_note
                )
                VALUES (%s, %s, %s, %s, %s)
                RETURNING
                    override_id,
                    claim_id,
                    original_decision,
                    override_decision,
                    reason_code,
                    reviewer_note,
                    created_at
                """,
                (clean_id, original_decision, new_decision, reason_code, note),
            ).fetchone()

            conn.execute(
                "UPDATE claims SET decision = %s WHERE claim_id = %s",
                (new_decision, clean_id),
            )
            conn.commit()
        except pg_errors.CheckViolation as exc:
            conn.rollback()
            raise HTTPException(
                status_code=400,
                detail=f"Database CHECK constraint rejected value: {exc.diag.message_primary or str(exc)}",
            ) from exc

    if inserted and inserted.get("created_at") is not None:
        inserted["created_at"] = inserted["created_at"].isoformat()
    return inserted


@app.get("/svc/api/overrides")
def list_overrides(limit: int = Query(default=25, ge=1, le=100)) -> dict:
    with get_conn() as conn:
        total = conn.execute(
            "SELECT COUNT(*)::int AS cnt FROM claim_overrides"
        ).fetchone()["cnt"]
        rows = conn.execute(
            """
            SELECT
                override_id,
                claim_id,
                original_decision,
                override_decision,
                reason_code,
                reviewer_note,
                created_at
            FROM claim_overrides
            ORDER BY created_at DESC, override_id DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()

    for r in rows:
        if r.get("created_at") is not None:
            r["created_at"] = r["created_at"].isoformat()

    return {"count": len(rows), "total": total, "items": rows}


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


@app.get("/svc/api/policies/search")
def search_policies(
    q: str = Query(..., min_length=2, max_length=500),
    limit: int = Query(default=3, ge=1, le=10),
    category: Optional[str] = Query(default=None),
) -> dict:
    cleaned_q = q.strip()
    if len(cleaned_q) < 2:
        raise HTTPException(
            status_code=400,
            detail="Search query must be at least 2 characters.",
        )

    vec_literal, model_name = embed_query(cleaned_q)

    with get_conn() as conn:
        if category:
            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    policy_section,
                    category,
                    content,
                    ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS score
                FROM policy_chunks
                WHERE embedding IS NOT NULL
                  AND category = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, category, vec_literal, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    chunk_id,
                    policy_section,
                    category,
                    content,
                    ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS score
                FROM policy_chunks
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, vec_literal, limit),
            ).fetchall()

    return {
        "query": cleaned_q,
        "model": model_name,
        "count": len(rows),
        "items": rows,
    }