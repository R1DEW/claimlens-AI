import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import psycopg
import sklearn
import skl2onnx
from dotenv import load_dotenv
from psycopg.rows import dict_row
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType, StringTensorType
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env.local", override=True)

CSV_PATH = ROOT / "backend" / "data" / "claims_synthetic.csv"
MODEL_DIR = ROOT / "backend" / "models"
MODEL_PATH = MODEL_DIR / "claim_risk.onnx"
META_PATH = MODEL_DIR / "model_meta.json"

NUM_COLS = ["claim_amount_inr", "days_since_delivery", "prior_claims_count"]
CAT_COLS = ["category", "claim_reason"]
FEATURE_COLS = NUM_COLS + CAT_COLS
LABEL_MAP = {"LEGITIMATE": 0, "FRAUDULENT": 1}
RANDOM_STATE = 42


def make_preprocessor() -> ColumnTransformer:
    # Each categorical column gets its own OneHotEncoder for clean skl2onnx conversion.
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_COLS),
            (
                "cat_category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["category"],
            ),
            (
                "cat_reason",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["claim_reason"],
            ),
        ]
    )


def build_candidates() -> list[tuple[str, Pipeline]]:
    return [
        (
            "logreg",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor()),
                    ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor()),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=6,
                            min_samples_leaf=5,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        ),
        (
            "rf_sigmoid_calibrated",
            Pipeline(
                steps=[
                    ("prep", make_preprocessor()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=RandomForestClassifier(
                                n_estimators=200,
                                max_depth=6,
                                min_samples_leaf=5,
                                random_state=RANDOM_STATE,
                            ),
                            method="sigmoid",
                            cv=5,
                        ),
                    ),
                ]
            ),
        ),
    ]


def compute_ece_and_bins(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5
) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(y_true)

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(probs[mask].mean())
        obs_rate = float(y_true[mask].mean())
        ece += (count / n) * abs(obs_rate - mean_pred)
        bins.append(
            {
                "bin": f"{lo:.2f}-{hi:.2f}",
                "count": count,
                "mean_pred": round(mean_pred, 4),
                "observed_rate": round(obs_rate, 4),
            }
        )
    return float(ece), bins


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 5) -> dict:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    ece, bins = compute_ece_and_bins(y_true, probs, n_bins=n_bins)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, clipped)), 4),
        "ece": round(ece, 4),
        "reliability_bins": bins,
    }


def make_onnx_inputs(df: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "claim_amount_inr": df["claim_amount_inr"].to_numpy(dtype=np.float32).reshape(-1, 1),
        "days_since_delivery": df["days_since_delivery"].to_numpy(dtype=np.float32).reshape(-1, 1),
        "prior_claims_count": df["prior_claims_count"].to_numpy(dtype=np.float32).reshape(-1, 1),
        "category": df["category"].astype(str).to_numpy(dtype=object).reshape(-1, 1),
        "claim_reason": df["claim_reason"].astype(str).to_numpy(dtype=object).reshape(-1, 1),
    }


def extract_pos_proba(raw_out) -> np.ndarray:
    if isinstance(raw_out, list):
        return np.array([float(row[1]) for row in raw_out], dtype=np.float32)
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, 1]
    return arr.reshape(-1)


def try_export_and_verify(pipe: Pipeline, X_check: pd.DataFrame, out_path: Path) -> float:
    initial_types = [
        ("claim_amount_inr", FloatTensorType([None, 1])),
        ("days_since_delivery", FloatTensorType([None, 1])),
        ("prior_claims_count", FloatTensorType([None, 1])),
        ("category", StringTensorType([None, 1])),
        ("claim_reason", StringTensorType([None, 1])),
    ]
    clf = pipe.named_steps["clf"]
    options = {type(clf): {"zipmap": False}}

    onnx_model = convert_sklearn(pipe, initial_types=initial_types, options=options)
    out_path.write_bytes(onnx_model.SerializeToString())

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    prob_output_name = sess.get_outputs()[1].name
    raw_onnx = sess.run([prob_output_name], make_onnx_inputs(X_check))[0]
    onnx_probs = extract_pos_proba(raw_onnx)
    sk_probs = pipe.predict_proba(X_check)[:, 1].astype(np.float32)

    max_diff = float(np.max(np.abs(onnx_probs - sk_probs)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity mismatch: max_abs_diff={max_diff:.6f}")
    return max_diff


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df[FEATURE_COLS].copy()
    for col in NUM_COLS:
        feat[col] = pd.to_numeric(feat[col], errors="raise").astype(np.float32)
        if feat[col].isna().any():
            raise ValueError(f"Missing numeric values found in column '{col}'")
    for col in CAT_COLS:
        feat[col] = feat[col].fillna("UNKNOWN").astype(str).str.strip()
    return feat


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    raw_labels = df["ground_truth_label"].fillna("MISSING").astype(str).str.strip().str.upper()
    unexpected = sorted(set(raw_labels.unique()) - set(LABEL_MAP.keys()))
    if unexpected:
        raise ValueError(
            f"Unexpected ground_truth_label values: {unexpected}. "
            f"Counts: {raw_labels.value_counts().to_dict()}"
        )

    y = raw_labels.map(LABEL_MAP).to_numpy(dtype=np.int64)
    X = prepare_features(df)

    dup_mask = df["image_sha256"].notna() & df["image_sha256"].duplicated(keep=False)
    dup_row_count = int(dup_mask.sum())
    dup_group_count = int(df.loc[dup_mask, "image_sha256"].nunique())
    categories = sorted(X["category"].unique().tolist())
    reasons = sorted(X["claim_reason"].unique().tolist())

    print(f"DATASET: rows={len(df)}, fraudulent={int(y.sum())}, legitimate={int((y == 0).sum())}")
    print(f"CATEGORIES ({len(categories)}): {categories}")
    print(f"CLAIM_REASONS ({len(reasons)}): {reasons}")
    print(f"DUPLICATE_IMAGE_SHA256: {dup_row_count} rows across {dup_group_count} shared hashes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_results = []
    candidates = dict(build_candidates())

    print("\n5-FOLD OUT-OF-FOLD COMPARISON (train split, n=300):")
    for name, pipe in candidates.items():
        oof_probs = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba"
        )[:, 1]
        metrics = evaluate_probs(y_train, oof_probs, n_bins=10)
        oof_results.append({"name": name, **{k: v for k, v in metrics.items() if k != "reliability_bins"}})
        print(
            f"  {name:<22} | ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} "
            f"| Brier={metrics['brier_score']:.4f} | LogLoss={metrics['log_loss']:.4f} | ECE={metrics['ece']:.4f}"
        )

    # Select by lowest Brier score (proper scoring rule: rewards ranking + calibration).
    ranked = sorted(oof_results, key=lambda r: (r["brier_score"], r["log_loss"]))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    winner_name = None
    holdout_metrics = None
    parity_diff = None

    for candidate in ranked:
        name = candidate["name"]
        split_pipe = dict(build_candidates())[name]
        split_pipe.fit(X_train, y_train)
        test_probs = split_pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_probs(y_test, test_probs, n_bins=5)

        try:
            # Verify ONNX export + runtime parity on the split model first.
            try_export_and_verify(split_pipe, X_test, MODEL_PATH)
        except Exception as exc:
            print(f"\nSKIPPED '{name}' for ONNX export ({type(exc).__name__}: {exc})")
            continue

        # Refit chosen pipeline on all 400 rows, re-export, and re-verify parity on all 400 rows.
        final_pipe = dict(build_candidates())[name]
        final_pipe.fit(X, y)
        parity_diff = try_export_and_verify(final_pipe, X, MODEL_PATH)
        winner_name = name
        holdout_metrics = metrics
        break

    if winner_name is None or holdout_metrics is None or parity_diff is None:
        raise RuntimeError("No candidate pipeline converted cleanly to ONNX.")

    onnx_size_kb = round(MODEL_PATH.stat().st_size / 1024.0, 2)
    print(f"\nSELECTED_MODEL: {winner_name} ({onnx_size_kb} KB, max_abs_diff={parity_diff:.6f})")
    print(
        f"HOLDOUT (n={len(X_test)}): ROC-AUC={holdout_metrics['roc_auc']:.4f} "
        f"| PR-AUC={holdout_metrics['pr_auc']:.4f} | Brier={holdout_metrics['brier_score']:.4f} "
        f"| LogLoss={holdout_metrics['log_loss']:.4f} | ECE={holdout_metrics['ece']:.4f}"
    )
    print("HOLDOUT_RELIABILITY_BINS:", holdout_metrics["reliability_bins"])

    meta = {
        "model_name": winner_name,
        "model_version": "1.0.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLS,
        "numeric_columns": NUM_COLS,
        "categorical_columns": CAT_COLS,
        "categories": categories,
        "claim_reasons": reasons,
        "target_positive_label": "FRAUDULENT",
        "is_synthetic": True,
        "row_counts": {
            "total": int(len(df)),
            "train_split": int(len(X_train)),
            "holdout_split": int(len(X_test)),
            "fraudulent": int(y.sum()),
            "legitimate": int((y == 0).sum()),
            "duplicate_sha256_rows": dup_row_count,
            "duplicate_sha256_groups": dup_group_count,
        },
        "oof_comparison": oof_results,
        "holdout_metrics": holdout_metrics,
        "onnx_parity_max_abs_diff": round(parity_diff, 8),
        "onnx_size_kb": onnx_size_kb,
        "versions": {
            "scikit_learn": sklearn.__version__,
            "skl2onnx": skl2onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "notes": (
            "Holdout metrics computed on the untouched 25% stratified split before final refit "
            "on all 400 synthetic rows. Stored risk_score values in Neon are produced directly "
            "by claim_risk.onnx and are in-sample for training demo display."
        ),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"WROTE: {MODEL_PATH} and {META_PATH}")

    # Score all claims straight from Neon using the exported ONNX artifact.
    database_url = os.environ.get("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in .env.local")

    with psycopg.connect(
        database_url,
        connect_timeout=15,
        prepare_threshold=None,
        row_factory=dict_row,
    ) as conn:
        db_rows = conn.execute(
            """
            SELECT
                claim_id,
                claim_amount_inr,
                days_since_delivery,
                prior_claims_count,
                category,
                claim_reason
            FROM claims
            ORDER BY claim_id
            """
        ).fetchall()

        if not db_rows:
            raise RuntimeError("claims table is empty. Run seed_claims.py first.")

        db_df = pd.DataFrame(db_rows)
        db_feat = prepare_features(db_df)
        sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        prob_output_name = sess.get_outputs()[1].name
        scores = extract_pos_proba(
            sess.run([prob_output_name], make_onnx_inputs(db_feat))[0]
        )

        updates = [
            (round(float(score), 6), cid)
            for score, cid in zip(scores, db_df["claim_id"].tolist())
        ]
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE claims SET risk_score = %s WHERE claim_id = %s",
                updates,
            )
            stats = cur.execute(
                """
                SELECT
                    COUNT(*)::int AS total,
                    COUNT(risk_score)::int AS scored,
                    ROUND(MIN(risk_score)::numeric, 4)::float AS min_s,
                    ROUND(AVG(risk_score)::numeric, 4)::float AS mean_s,
                    ROUND(MAX(risk_score)::numeric, 4)::float AS max_s
                FROM claims
                """
            ).fetchone()
        conn.commit()

    print(f"SCORED_IN_NEON: {stats}")


if __name__ == "__main__":
    main()