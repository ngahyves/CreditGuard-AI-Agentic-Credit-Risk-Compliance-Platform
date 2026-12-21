"""Reproduce the exact CreditGuard training pipeline, then diagnose and fix
the Brier score miscalibration.

Pipeline reproduced (same as src/models/train.py):
  ml_ready_data.parquet (86 features + TARGET + id)
    → train_test_split(test_size=config.training.test_size, seed=config.project.seed)
    → UnsupervisedFeatures().fit(X_train_raw)          # 11 cluster features
    → transform X_train / X_test → pd.concat
    → sanitize column names (regex)                    # LightGBM needs clean names
    → LightGBM(scale_pos_weight=weight)                # weight from y_train
    → predict → Brier

Then:
  - Sub-split X_train_enriched into fit (80%) + cal (20%)
  - Fit a fresh LightGBM on fit (same recipe), calibrate on cal (unseen)
  - Compare raw vs Platt vs Isotonic Brier on X_test (never seen)

Run: python scripts/test_calibration.py
"""

import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    auc,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from scipy.stats import ks_2samp

# ─── Config ───────────────────────────────────────────────────────────
CONFIG_PATH = Path("config/config.yaml")
TARGET = "TARGET"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Same regex as IntelliLoanTrainer._sanitize_column_names."""
    df.columns = [re.sub(r"[^a-zA-Z0-9_]", "_", c) for c in df.columns]
    return df


def metrics(y_true, y_proba, label: str) -> dict:
    """AUC / Gini / KS / PR-AUC / Brier — banking metrics."""
    auc_roc = roc_auc_score(y_true, y_proba)
    gini = 2 * auc_roc - 1

    df = pd.DataFrame({"t": y_true, "p": y_proba})
    ks = ks_2samp(df[df.t == 0]["p"], df[df.t == 1]["p"]).statistic

    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = auc(rec, prec)

    brier = brier_score_loss(y_true, y_proba)

    print(f"  {label:<24} AUC={auc_roc:.4f}  Gini={gini:.4f}  "
          f"KS={ks:.4f}  PR-AUC={pr_auc:.4f}  Brier={brier:.4f}")
    return {"auc": auc_roc, "gini": gini, "ks": ks,
            "pr_auc": pr_auc, "brier": brier}


def naive_brier(y_true) -> float:
    """Brier of the naive baseline: predict the base rate for everyone."""
    p = float(y_true.mean())
    return float(np.mean((p - y_true) ** 2))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-10, 1 - 1e-10)
    return np.log(p / (1 - p))


def main() -> None:
    # ─── 1. Load config ───────────────────────────────────────────────
    cfg = load_config()
    processed = Path(cfg["data_paths"]["processed"])
    data_file = processed / cfg["tables"]["ml_ready_data"]
    seed = int(cfg["project"]["seed"])
    test_size = float(cfg["training"]["test_size"])
    main_key = cfg["fusion"]["main_key"]

    if not data_file.exists():
        sys.exit(f"ml_ready_data not found: {data_file}")

    print(f"Loading {data_file}")
    df = pd.read_parquet(data_file)
    print(f"  shape={df.shape}  default_rate={df[TARGET].mean():.4f}")

    # ─── 2. Reproduce the exact split ────────────────────────────────
    X = df.drop(columns=[TARGET, main_key])
    y = df[TARGET].astype(int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed,
    )
    print(f"  train={len(X_train_raw)}  test={len(X_test_raw)} "
          f"(seed={seed}, test_size={test_size})")

    # ─── 3. Reproduce the unsupervised enrichment (11 clusters) ──────
    print("\nFitting UnsupervisedFeatures on X_train_raw (11 clusters: KMeans + HDBSCAN)...")
    try:
        from src.models.unsupervised import UnsupervisedFeatures
    except ImportError as e:
        sys.exit(f"Cannot import UnsupervisedFeatures: {e}")

    unsup = UnsupervisedFeatures()
    unsup.fit(X_train_raw)

    X_train_enriched = pd.concat(
        [X_train_raw, unsup.transform(X_train_raw)], axis=1
    ).astype(np.float32)
    X_test_enriched = pd.concat(
        [X_test_raw, unsup.transform(X_test_raw)], axis=1
    ).astype(np.float32)

    # ─── 4. Sanitize column names ────────────────────────────────────
    X_train_enriched = sanitize_columns(X_train_enriched)
    X_test_enriched = sanitize_columns(X_test_enriched)
    print(f"  enriched features: {X_train_enriched.shape[1]} "
          f"(= {X_train_raw.shape[1]} + 11 clusters)")

    # ─── 5. Sub-split train for calibration (unseen by the model) ────
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_train_enriched, y_train, test_size=0.2,
        stratify=y_train, random_state=seed,
    )
    print(f"  fit={len(X_fit)}  cal={len(X_cal)} (20% holdout for calibration)")

    # ─── 6. Fit LightGBM with scale_pos_weight ───────────────────────
    weight = float((y_fit == 0).sum() / (y_fit == 1).sum())
    print(f"  scale_pos_weight={weight:.2f}")

    print("\nFitting LightGBM (with scale_pos_weight)...")
    model = LGBMClassifier(
        n_estimators=500,
        num_leaves=50,
        learning_rate=0.05,
        scale_pos_weight=weight,
        random_state=seed,
        verbosity=-1,
        n_jobs=-1,
    )
    model.fit(X_fit, y_fit)

    # ─── 7. Predict on X_test (never seen) ───────────────────────────
    y_proba_raw = model.predict_proba(X_test_enriched)[:, 1]
    naive = naive_brier(y_test.values)

    print(f"\n{'='*78}")
    print("BEFORE CALIBRATION")
    print(f"{'='*78}")
    print(f"  Naive baseline (predict {y_test.mean():.4f}): "
          f"Brier = {naive:.4f}")
    raw = metrics(y_test.values, y_proba_raw, "raw")

    # ─── 8. Platt (logistic regression on logits) ────────────────────
    # Fit on the model's predictions on X_cal (unseen by the model).
    print("\nFitting Platt scaling (logistic on logits)...")
    logits_cal = logit(model.predict_proba(X_cal)[:, 1]).reshape(-1, 1)
    logits_test = logit(y_proba_raw).reshape(-1, 1)
    platt = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)
    platt.fit(logits_cal, y_cal.values)
    y_proba_platt = platt.predict_proba(logits_test)[:, 1]

    print(f"\n{'='*78}")
    print("AFTER PLATT")
    print(f"{'='*78}")
    platt_m = metrics(y_test.values, y_proba_platt, "platt")

    # ─── 9. Isotonic ────────────────────────────────────────────────
    print("\nFitting Isotonic regression...")
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(model.predict_proba(X_cal)[:, 1], y_cal.values)
    y_proba_iso = iso.predict(y_proba_raw)

    print(f"\n{'='*78}")
    print("AFTER ISOTONIC")
    print(f"{'='*78}")
    iso_m = metrics(y_test.values, y_proba_iso, "isotonic")

    # ─── 10. Comparison ─────────────────────────────────────────────
    print(f"\n{'='*78}")
    print("COMPARISON")
    print(f"{'='*78}")
    print(f"{'Method':<26} {'AUC':>8} {'Gini':>8} {'KS':>8} "
          f"{'PR-AUC':>8} {'Brier':>8}")
    print("-" * 72)
    print(f"{'Naive (base rate)':<26} {'—':>8} {'—':>8} {'—':>8} "
          f"{'—':>8} {naive:>8.4f}")
    for name, m in [("Raw (scale_pos_weight)", raw),
                    ("Platt", platt_m),
                    ("Isotonic", iso_m)]:
        print(f"{name:<26} {m['auc']:>8.4f} {m['gini']:>8.4f} "
              f"{m['ks']:>8.4f} {m['pr_auc']:>8.4f} {m['brier']:>8.4f}")

    # ─── 11. Verdict ────────────────────────────────────────────────
    print(f"\n{'='*78}")
    print("VERDICT")
    print(f"{'='*78}")
    for name, m in [("Raw", raw), ("Platt", platt_m), ("Isotonic", iso_m)]:
        flag = "WORSE" if m["brier"] > naive else "BETTER"
        print(f"  {name:<10} Brier={m['brier']:.4f}  ({flag} than naive {naive:.4f})")

    best_name, best_m = min(
        [("Platt", platt_m), ("Isotonic", iso_m)],
        key=lambda kv: kv[1]["brier"],
    )
    print(f"\n  Best calibration: {best_name}  "
          f"(Brier={best_m['brier']:.4f}, "
          f"delta vs raw = {best_m['brier'] - raw['brier']:+.4f})")

    # Note about the reported 0.18
    print(f"\n  Reminder: the 0.18 reported in training was measured with the")
    print(f"  Optuna-tuned champion on the exact same X_test. This script")
    print(f"  retrains with reasonable defaults (500 trees, 50 leaves, lr=0.05)")
    print(f"  on 80% of train — Brier may differ slightly, but the diagnosis")
    print(f"  (miscalibration due to scale_pos_weight) holds.")

    # Save
    out = Path("reports/calibration_diagnosis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "naive_brier": naive,
        "raw": raw,
        "platt": platt_m,
        "isotonic": iso_m,
        "scale_pos_weight": weight,
        "n_train": int(len(X_train_enriched)),
        "n_test": int(len(X_test_enriched)),
        "n_fit": int(len(X_fit)),
        "n_cal": int(len(X_cal)),
    }, indent=2))
    print(f"\n  Report saved: {out}")


if __name__ == "__main__":
    main()