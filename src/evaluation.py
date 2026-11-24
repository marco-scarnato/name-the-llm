"""Protocollo di valutazione unificato (Balanced Accuracy, Log-Loss, Family Acc, ECE) e registro OOF."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss, recall_score

try:
    from .env import ProjectEnv
except ImportError:
    from env import ProjectEnv


def get_family(model_name: str) -> str:
    """Mappa uno dei 18 modelli nella rispettiva famiglia."""
    if model_name.startswith("claude"):
        return "anthropic"
    if model_name.startswith("gemini"):
        return "google"
    if model_name.startswith("gpt"):
        return "openai"
    if model_name.startswith("glm"):
        return "zai"
    if model_name.startswith("kimi"):
        return "moonshot"
    if model_name.startswith("qwen"):
        return "qwen"
    return "other"


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalizza e stabilizza numericamente una matrice di probabilità."""
    p = np.asarray(probs, dtype=np.float64)
    if np.isnan(p).any() or np.isinf(p).any():
        raise ValueError("Probabilità OOF contengono NaN o Inf")
    p = np.clip(p, eps, 1.0)
    row_sums = p.sum(axis=1, keepdims=True)
    return p / row_sums


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (Guo et al., 2017) sulla confidenza massima per riga."""
    p = normalize_probs(probs)
    conf = p.max(axis=1)
    preds = p.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate_oof(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    name: str = "model",
) -> dict[str, Any]:
    """Calcola tutte le metriche canoniche su predizioni OOF `(N, 18)`."""
    p = normalize_probs(probs)
    preds = p.argmax(axis=1)
    n_classes = len(classes)

    ba = float(balanced_accuracy_score(y_true, preds))
    exact_acc = float(np.mean(y_true == preds))
    ll = float(log_loss(y_true, p, labels=list(range(n_classes))))
    ece = compute_ece(y_true, p)

    true_fam = [get_family(classes[i]) for i in y_true]
    pred_fam = [get_family(classes[i]) for i in preds]
    fam_acc = float(np.mean([a == b for a, b in zip(true_fam, pred_fam)]))
    within_fam_errors = sum(
        (a == b) and (yi != pi)
        for a, b, yi, pi in zip(true_fam, pred_fam, y_true, preds)
    )
    total_errors = int(np.sum(y_true != preds))

    # Recall medio condizionato all'aver indovinato la famiglia (misura separazione fratelli)
    correct_fam_mask = np.array([a == b for a, b in zip(true_fam, pred_fam)])
    within_fam_acc = (
        float(np.mean(y_true[correct_fam_mask] == preds[correct_fam_mask]))
        if correct_fam_mask.any()
        else 0.0
    )

    recalls = recall_score(y_true, preds, labels=list(range(n_classes)), average=None, zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=list(range(n_classes)))
    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                pairs.append({"count": int(cm[i, j]), "true": classes[i], "pred": classes[j]})
    pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "name": name,
        "balanced_accuracy": ba,
        "exact_accuracy": exact_acc,
        "log_loss": ll,
        "family_accuracy": fam_acc,
        "within_family_accuracy": within_fam_acc,
        "within_family_error_share": float(within_fam_errors / max(total_errors, 1)),
        "ece": ece,
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
        "top_confusions": pairs[:15],
    }


def save_oof_prediction(
    model_name: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: list[str],
    env: ProjectEnv,
    stage: str,
    extra_meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Salva OOF `(N, 18)` in `.npy` + report metriche `.json` sotto `artifacts/oof/`."""
    p = normalize_probs(probs)
    expected_shape = (len(y_true), len(classes))
    if p.shape != expected_shape:
        raise ValueError(f"Shape OOF errata per {model_name}: {p.shape} != {expected_shape}")

    oof_dir = env.artifacts_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    np.save(oof_dir / f"{model_name}.npy", p.astype(np.float64))

    metrics = evaluate_oof(y_true, p, classes, name=model_name)
    metrics["stage"] = stage
    metrics["updated_at"] = datetime.now(timezone.utc).isoformat()
    if extra_meta:
        metrics["meta"] = extra_meta

    (oof_dir / f"{model_name}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_all_oofs(
    env: ProjectEnv,
    include_ensembles: bool = False,
) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Carica tutte le predizioni OOF disponibili da `artifacts/oof/`."""
    found: dict[str, tuple[np.ndarray, dict[str, Any]]] = {}
    oof_dir = env.artifacts_dir / "oof"
    if not oof_dir.is_dir():
        return found

    for npy_path in sorted(oof_dir.glob("*.npy")):
        name = npy_path.stem
        if not include_ensembles and name.startswith("ensemble_"):
            continue
        meta_path = oof_dir / f"{name}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"name": name}
        found[name] = (np.load(npy_path), meta)
    return found


def update_experiments_log(entries: list[dict[str, Any]], env: ProjectEnv) -> Path:
    """Aggiorna `artifacts/experiments.json` con il riepilogo compatto ordinato per Balanced Accuracy."""
    summary = [
        {
            "name": e["name"],
            "stage": e.get("stage", "unknown"),
            "balanced_accuracy": round(float(e["balanced_accuracy"]), 5),
            "log_loss": round(float(e["log_loss"]), 5),
            "family_accuracy": round(float(e["family_accuracy"]), 5),
            "within_family_accuracy": round(float(e.get("within_family_accuracy", 0.0)), 5),
            "ece": round(float(e["ece"]), 5),
            "updated_at": e.get("updated_at"),
        }
        for e in entries
    ]
    summary.sort(key=lambda x: x["balanced_accuracy"], reverse=True)
    out_path = env.artifacts_dir / "experiments.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path
