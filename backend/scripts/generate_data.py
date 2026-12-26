import csv
import hashlib
import json
import math
import random
from pathlib import Path

SEED = 42
NUM_CLAIMS = 400
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend" / "data"

CATEGORIES = {
    "Electronics": (1500, 35000),
    "Fashion": (499, 4500),
    "Footwear": (799, 6500),
    "Home & Kitchen": (599, 12000),
    "Beauty": (299, 2800),
}

REASONS = [
    "DAMAGED_ON_ARRIVAL",
    "WRONG_ITEM",
    "MISSING_ACCESSORY",
    "DEFECTIVE_PRODUCT",
    "SIZE_FIT_ISSUE",
    "EMPTY_BOX",
]

POLICIES = [
    {
        "chunk_id": "POL-GEN-001",
        "policy_section": "General Return Window",
        "category": "General",
        "content": (
            "Standard return and refund claims must be raised within 10 calendar days "
            "of confirmed delivery. Claims submitted after 10 days require manual review "
            "unless covered under manufacturer warranty."
        ),
    },
    {
        "chunk_id": "POL-GEN-002",
        "policy_section": "Auto-Approval Threshold",
        "category": "General",
        "content": (
            "Low-risk claims under INR 2,000 from customers with zero prior claims in the "
            "past 90 days and a valid delivery window qualify for automated approval, "
            "subject to clean evidence checks."
        ),
    },
    {
        "chunk_id": "POL-GEN-003",
        "policy_section": "High-Value Claim Escalation",
        "category": "General",
        "content": (
            "Any refund or replacement claim exceeding INR 5,000 must be routed for manual "
            "review with GST invoice verification and unboxing or damage photo proof."
        ),
    },
    {
        "chunk_id": "POL-FRAUD-001",
        "policy_section": "Duplicate Evidence Check",
        "category": "General",
        "content": (
            "Uploaded claim images are checked against historical evidence using SHA-256 "
            "exact hashing and visual embedding similarity. Reused photos trigger mandatory "
            "manual review or rejection."
        ),
    },
    {
        "chunk_id": "POL-FRAUD-002",
        "policy_section": "Repeat Claims & Velocity",
        "category": "General",
        "content": (
            "Customers filing 3 or more claims within a rolling period, or submitting "
            "multiple claims against the same order_id, are flagged for elevated fraud risk "
            "and excluded from auto-approval."
        ),
    },
    {
        "chunk_id": "POL-ELEC-001",
        "policy_section": "Electronics Damage & Empty Box",
        "category": "Electronics",
        "content": (
            "Electronics claims for EMPTY_BOX, DAMAGED_ON_ARRIVAL, or MISSING_ACCESSORY "
            "must be reported within 48 hours (2 days) of delivery where Open Box Delivery "
            "applies, with serial number clearly visible."
        ),
    },
    {
        "chunk_id": "POL-ELEC-002",
        "policy_section": "Electronics Defective Product",
        "category": "Electronics",
        "content": (
            "DEFECTIVE_PRODUCT claims for Electronics within 7 days of delivery are eligible "
            "for brand technician inspection or replacement before full refund processing."
        ),
    },
    {
        "chunk_id": "POL-FASH-001",
        "policy_section": "Fashion & Footwear Returns",
        "category": "Fashion",
        "content": (
            "Fashion items returned for SIZE_FIT_ISSUE or WRONG_ITEM must retain original "
            "price tags, brand packaging, and show no signs of wear. Return window is 10 days."
        ),
    },
    {
        "chunk_id": "POL-FOOT-001",
        "policy_section": "Footwear Condition Verification",
        "category": "Footwear",
        "content": (
            "Footwear claims must include clear sole and box-label photos within 10 days of "
            "delivery. Scuffed outsoles or missing shoe boxes disqualify instant refunds."
        ),
    },
    {
        "chunk_id": "POL-HOME-001",
        "policy_section": "Home & Kitchen Transit Damage",
        "category": "Home & Kitchen",
        "content": (
            "Breakage or transit damage in Home & Kitchen products requires photos of both "
            "the damaged item and outer shipping carton within 7 days of delivery."
        ),
    },
    {
        "chunk_id": "POL-BEAU-001",
        "policy_section": "Beauty Hygiene & Seal Policy",
        "category": "Beauty",
        "content": (
            "Beauty products are non-returnable once unsealed unless the customer received "
            "a WRONG_ITEM, expired batch, or DAMAGED_ON_ARRIVAL leak reported within 5 days."
        ),
    },
]


def make_sha256(seed_text: str) -> str:
    return hashlib.sha256(seed_text.encode("utf-8")).hexdigest()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    category_names = list(CATEGORIES.keys())
    category_weights = [0.30, 0.22, 0.18, 0.18, 0.12]
    reason_weights = [0.24, 0.16, 0.14, 0.20, 0.14, 0.12]

    rows = []
    seen_orders = []
    fraud_hashes = []
    legit_hashes = []

    for i in range(1, NUM_CLAIMS + 1):
        claim_id = f"CLM-{i:04d}"
        customer_id = f"CUST-{rng.randint(1, 220):03d}"
        category = rng.choices(category_names, weights=category_weights, k=1)[0]
        low, high = CATEGORIES[category]
        claim_amount_inr = round(rng.uniform(low, high), 2)

        reason = rng.choices(REASONS, weights=reason_weights, k=1)[0]
        if reason == "SIZE_FIT_ISSUE" and category not in ("Fashion", "Footwear"):
            reason = "DEFECTIVE_PRODUCT"

        days_since_delivery = rng.choices(
            [rng.randint(0, 3), rng.randint(4, 10), rng.randint(11, 25)],
            weights=[0.38, 0.44, 0.18],
            k=1,
        )[0]
        prior_claims_count = rng.choices(
            [0, 1, 2, 3, 4, 5],
            weights=[0.42, 0.24, 0.15, 0.10, 0.06, 0.03],
            k=1,
        )[0]

        # Probabilistic fraud signal (avoids rigid rule-based separation)
        logit = -2.6
        logit += 0.65 * prior_claims_count
        logit += 0.08 * max(days_since_delivery - 7, 0)
        logit += 0.85 if claim_amount_inr > 5000 else 0.0
        logit += 0.70 if claim_amount_inr > 15000 else 0.0
        logit += 1.05 if reason == "EMPTY_BOX" else 0.0
        logit += 0.35 if reason == "DAMAGED_ON_ARRIVAL" else 0.0
        logit -= 0.75 if reason == "SIZE_FIT_ISSUE" else 0.0

        fraud_prob = 1.0 / (1.0 + math.exp(-logit))
        is_fraud = rng.random() < fraud_prob
        ground_truth_label = "FRAUDULENT" if is_fraud else "LEGITIMATE"

        # Simulate repeated order_id and recycled photo hashes
        if seen_orders and (
            (is_fraud and rng.random() < 0.16)
            or (not is_fraud and rng.random() < 0.03)
        ):
            order_id = rng.choice(seen_orders)
        else:
            order_id = f"ORD-{10000 + i}"
            seen_orders.append(order_id)

        if is_fraud and fraud_hashes and rng.random() < 0.24:
            image_sha256 = rng.choice(fraud_hashes)
        elif not is_fraud and legit_hashes and rng.random() < 0.02:
            image_sha256 = rng.choice(legit_hashes)
        else:
            image_sha256 = make_sha256(f"{claim_id}:{order_id}:{SEED}")
            if is_fraud:
                fraud_hashes.append(image_sha256)
            else:
                legit_hashes.append(image_sha256)

        rows.append(
            {
                "claim_id": claim_id,
                "order_id": order_id,
                "customer_id": customer_id,
                "category": category,
                "claim_reason": reason,
                "claim_amount_inr": f"{claim_amount_inr:.2f}",
                "days_since_delivery": days_since_delivery,
                "prior_claims_count": prior_claims_count,
                "image_path": f"/samples/{claim_id.lower()}.jpg",
                "image_sha256": image_sha256,
                "decision": "PENDING",
                "is_synthetic": "true",
                "ground_truth_label": ground_truth_label,
            }
        )

    claims_csv = DATA_DIR / "claims_synthetic.csv"
    with claims_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    policies_json = DATA_DIR / "policies.json"
    with policies_json.open("w", encoding="utf-8") as f:
        json.dump(POLICIES, f, indent=2, ensure_ascii=False)

    fraud_count = sum(1 for r in rows if r["ground_truth_label"] == "FRAUDULENT")
    unique_hashes = len({r["image_sha256"] for r in rows})
    unique_orders = len({r["order_id"] for r in rows})

    print(f"Saved {len(rows)} claims to {claims_csv}")
    print(f"Fraudulent: {fraud_count} ({fraud_count / len(rows) * 100:.1f}%) | Legitimate: {len(rows) - fraud_count}")
    print(f"Duplicate image_sha256 rows: {len(rows) - unique_hashes}")
    print(f"Repeated order_id rows: {len(rows) - unique_orders}")
    print(f"Saved {len(POLICIES)} policy chunks to {policies_json}")


if __name__ == "__main__":
    main()