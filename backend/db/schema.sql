-- Enable vector storage and similarity search inside PostgreSQL
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Return/refund policy snippets for RAG retrieval
CREATE TABLE IF NOT EXISTS policy_chunks (
    chunk_id        TEXT PRIMARY KEY,
    policy_section  TEXT NOT NULL,
    category        TEXT NOT NULL,
    content         TEXT NOT NULL,
    embedding       VECTOR(768),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. E-commerce claims (synthetic evaluation rows + future live rows)
CREATE TABLE IF NOT EXISTS claims (
    claim_id            TEXT PRIMARY KEY,
    order_id            TEXT NOT NULL,
    customer_id         TEXT NOT NULL,
    category            TEXT NOT NULL,
    claim_reason        TEXT NOT NULL,
    claim_amount_inr    NUMERIC(12, 2) NOT NULL CHECK (claim_amount_inr >= 0),
    days_since_delivery INT NOT NULL CHECK (days_since_delivery >= 0),
    prior_claims_count  INT NOT NULL DEFAULT 0 CHECK (prior_claims_count >= 0),
    image_path          TEXT,
    image_sha256        TEXT,
    image_embedding     VECTOR(768),
    risk_score          DOUBLE PRECISION CHECK (risk_score BETWEEN 0 AND 1),
    decision            TEXT NOT NULL DEFAULT 'PENDING'
                        CHECK (decision IN ('PENDING', 'AUTO_APPROVE', 'MANUAL_REVIEW', 'REJECT')),
    is_synthetic        BOOLEAN NOT NULL DEFAULT TRUE,
    ground_truth_label  TEXT CHECK (ground_truth_label IN ('LEGITIMATE', 'FRAUDULENT')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Audit trail for human-in-the-loop overrides
CREATE TABLE IF NOT EXISTS claim_overrides (
    override_id        BIGSERIAL PRIMARY KEY,
    claim_id           TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    original_decision  TEXT NOT NULL
                       CHECK (original_decision IN ('PENDING', 'AUTO_APPROVE', 'MANUAL_REVIEW', 'REJECT')),
    override_decision  TEXT NOT NULL
                       CHECK (override_decision IN ('AUTO_APPROVE', 'MANUAL_REVIEW', 'REJECT')),
    reason_code        TEXT NOT NULL,
    reviewer_note      TEXT,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Standard B-tree indexes for fast lookups and joins
CREATE INDEX IF NOT EXISTS idx_claims_order_id ON claims (order_id);
CREATE INDEX IF NOT EXISTS idx_claims_decision ON claims (decision);
CREATE INDEX IF NOT EXISTS idx_claims_image_sha256 ON claims (image_sha256);
CREATE INDEX IF NOT EXISTS idx_overrides_claim_id ON claim_overrides (claim_id);

-- HNSW vector indexes using cosine distance (<=>)
CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_claims_image_embedding
    ON claims USING hnsw (image_embedding vector_cosine_ops);