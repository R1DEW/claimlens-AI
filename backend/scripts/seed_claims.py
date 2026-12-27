import csv
import os
from decimal import Decimal
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env.local", override=True)

CSV_PATH = ROOT / "backend" / "data" / "claims_synthetic.csv"


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"true", "1", "yes", "t"}


def clean_optional(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in .env.local")
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    records = []
    with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(
                (
                    row["claim_id"].strip(),
                    row["order_id"].strip(),
                    row["customer_id"].strip(),
                    row["category"].strip(),
                    row["claim_reason"].strip(),
                    Decimal(row["claim_amount_inr"].strip()),
                    int(row["days_since_delivery"].strip()),
                    int(row["prior_claims_count"].strip()),
                    clean_optional(row.get("image_path")),
                    clean_optional(row.get("image_sha256")),
                    row["decision"].strip(),
                    parse_bool(row["is_synthetic"]),
                    clean_optional(row.get("ground_truth_label")),
                )
            )

    if not records:
        raise RuntimeError("No data rows found in claims_synthetic.csv")

    sql = """
        INSERT INTO claims (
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
            decision,
            is_synthetic,
            ground_truth_label
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (claim_id) DO UPDATE SET
            order_id = EXCLUDED.order_id,
            customer_id = EXCLUDED.customer_id,
            category = EXCLUDED.category,
            claim_reason = EXCLUDED.claim_reason,
            claim_amount_inr = EXCLUDED.claim_amount_inr,
            days_since_delivery = EXCLUDED.days_since_delivery,
            prior_claims_count = EXCLUDED.prior_claims_count,
            image_path = EXCLUDED.image_path,
            image_sha256 = EXCLUDED.image_sha256,
            is_synthetic = EXCLUDED.is_synthetic,
            ground_truth_label = EXCLUDED.ground_truth_label
    """

    with psycopg.connect(
        database_url,
        connect_timeout=15,
        prepare_threshold=None,
    ) as conn:
        with conn.cursor() as cur:
            cur.executemany(sql, records)
            total, unscored = cur.execute(
                "SELECT COUNT(*)::int, COUNT(*) FILTER (WHERE risk_score IS NULL)::int FROM claims"
            ).fetchone()
            label_rows = cur.execute(
                """
                SELECT COALESCE(ground_truth_label, 'NULL'), COUNT(*)::int
                FROM claims
                GROUP BY 1
                ORDER BY 1
                """
            ).fetchall()
        conn.commit()

    print(f"SEEDED_FROM_CSV: {len(records)} rows")
    print(f"CLAIMS_IN_DB: total={total}, unscored={unscored}")
    print(f"LABEL_COUNTS: {dict(label_rows)}")


if __name__ == "__main__":
    main()