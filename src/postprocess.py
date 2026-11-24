"""Calibrazione probabilità, Meta-Stacking Nested CV, Post-Processing e validazione submission."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

try:
    from .evaluation import evaluate_oof, normalize_probs
except ImportError:
    from evaluation import evaluate_oof, normalize_probs


def temperature_scale_probs(probs: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Applica Temperature Scaling in spazio log-probabilità: softmax(log(P) / T)."""
    p = normalize_probs(probs, eps=1e-12)
    log_p = np.log(p)
    return softmax(log_p / max(float(temp), 1e-3), axis=1)


def fit_temperature_scaling(
    probs: np.ndarray,
    y_true: np.ndarray,
    bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, float]:
    """Trova lo scalare T > 0 che minimizza la Multi-Class Log-Loss (Guo et al., 2017)."""
    p = normalize_probs(probs, eps=1e-12)
    log_p = np.log(p)
    n_classes = p.shape[1]
    labels = list(range(n_classes))

    def objective(t: float) -> float:
        scaled = softmax(log_p / t, axis=1)
        return float(log_loss(y_true, scaled, labels=labels))

    res = minimize_scalar(objective, bounds=bounds, method="bounded")
    best_t = float(res.x)
    return best_t, float(res.fun)


def fit_nested_oof_temperatures(
    probs: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, float, list[float]]:
    """Calibra un modello in Nested CV (zero overfitting su OOF) e stima T finale per il test."""
    cal_oof = np.zeros_like(probs, dtype=np.float64)
    fold_temps = []
    for tr_idx, va_idx in splits:
        t_fold, _ = fit_temperature_scaling(probs[tr_idx], y_true[tr_idx])
        fold_temps.append(t_fold)
        cal_oof[va_idx] = temperature_scale_probs(probs[va_idx], t_fold)

    full_temp, _ = fit_temperature_scaling(probs, y_true)
    return cal_oof, full_temp, fold_temps


def _combine_probs(
    model_names: list[str],
    prob_dict: dict[str, np.ndarray],
    weights: np.ndarray,
    mode: str = "logprob",
) -> np.ndarray:
    """Combina matrici di probabilità secondo i pesi su simplesso ('logprob' o 'linear')."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    w_sum = w.sum()
    if w_sum <= 0:
        w = np.ones(len(model_names), dtype=np.float64) / len(model_names)
    else:
        w = w / w_sum

    if mode == "logprob":
        log_blend = sum(
            wi * np.log(normalize_probs(prob_dict[m], eps=1e-12))
            for m, wi in zip(model_names, w)
            if wi > 0
        )
        return softmax(log_blend, axis=1)
    if mode == "linear":
        lin_blend = sum(
            wi * normalize_probs(prob_dict[m], eps=1e-12)
            for m, wi in zip(model_names, w)
            if wi > 0
        )
        return normalize_probs(lin_blend, eps=1e-12)
    raise ValueError(f"Modalità ensemble non supportata: {mode}")


def _fit_simplex_weights(
    model_names: list[str],
    prob_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    mode: str = "logprob",
    l2_reg: float = 1e-2,
) -> np.ndarray:
    """Ottimizza pesi non negativi a somma 1 minimizzando Log-Loss + regolarizzazione uniforme."""
    k = len(model_names)
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    n_classes = prob_dict[model_names[0]].shape[1]
    labels = list(range(n_classes))
    uniform = np.ones(k, dtype=np.float64) / k

    if mode == "logprob":
        stacked = np.stack([np.log(normalize_probs(prob_dict[m], eps=1e-12)) for m in model_names], axis=0)

        def loss_fn(w: np.ndarray) -> float:
            p = softmax(np.tensordot(w, stacked, axes=(0, 0)), axis=1)
            return float(log_loss(y_true, p, labels=labels) + l2_reg * np.sum((w - uniform) ** 2))
    else:
        stacked = np.stack([normalize_probs(prob_dict[m], eps=1e-12) for m in model_names], axis=0)

        def loss_fn(w: np.ndarray) -> float:
            p = normalize_probs(np.tensordot(w, stacked, axes=(0, 0)), eps=1e-12)
            return float(log_loss(y_true, p, labels=labels) + l2_reg * np.sum((w - uniform) ** 2))

    bounds = [(0.0, 1.0)] * k
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, uniform, method="SLSQP", bounds=bounds, constraints=cons)
    w = np.clip(res.x if res.success else uniform, 0.0, 1.0)
    return w / max(w.sum(), 1e-12)


def optimize_class_multipliers_nested(
    probs: np.ndarray,
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    reg: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Ottimizza moltiplicatori di classe (w_k * P_ik) in Nested CV; attiva solo se migliora davvero."""
    n_classes = probs.shape[1]
    raw_ba = float(balanced_accuracy_score(y_true, probs.argmax(axis=1)))

    def _fit_mult(p_sub: np.ndarray, y_sub: np.ndarray) -> np.ndarray:
        mult = np.ones(n_classes, dtype=np.float64)
        grid = np.linspace(0.6, 1.6, 21)
        for _ in range(2):
            for c in range(n_classes):
                best_m, best_score = mult[c], -1e9
                for cand in grid:
                    trial = mult.copy()
                    trial[c] = cand
                    ba = float(balanced_accuracy_score(y_sub, (p_sub * trial).argmax(axis=1)))
                    pen = reg * float(np.mean((trial - 1.0) ** 2))
                    score = ba - pen
                    if score > best_score:
                        best_score = score
                        best_m = cand
                mult[c] = best_m
        return mult

    nested_oof_preds = np.zeros(len(y_true), dtype=np.int64)
    fold_mults = []
    for tr_idx, va_idx in splits:
        m_fold = _fit_mult(probs[tr_idx], y_true[tr_idx])
        fold_mults.append(m_fold)
        nested_oof_preds[va_idx] = (probs[va_idx] * m_fold).argmax(axis=1)

    nested_ba = float(balanced_accuracy_score(y_true, nested_oof_preds))
    if nested_ba > raw_ba + 0.002:
        full_mult = np.mean(fold_mults, axis=0)
        return nested_oof_preds, full_mult, True
    return probs.argmax(axis=1), np.ones(n_classes, dtype=np.float64), False


def soft_sinkhorn(probs: np.ndarray, reg_tau: float = 1.0, n_iters: int = 20) -> np.ndarray:
    """Optimal Transport morbido (Sinkhorn-Knopp) con guardrail per batch piccoli."""
    p = normalize_probs(probs, eps=1e-12)
    n_samples, n_classes = p.shape
    # Guardrail fondamentale: in test locali/interattivi (es. N=3) non forzare il bilanciamento!
    if n_samples < max(36, 2 * n_classes):
        return p

    mat = np.power(p, 1.0 / max(reg_tau, 1e-3))
    target_col_sum = n_samples / float(n_classes)
    for _ in range(n_iters):
        mat = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1e-12)
        mat = mat * (target_col_sum / np.maximum(mat.sum(axis=0, keepdims=True), 1e-12))
    mat = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1e-12)
    return mat


def fit_calibrated_ensemble(
    oof_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    model_stages: Optional[dict[str, str]] = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    """Calibra i modelli disponibili, seleziona lo stacker in Nested CV e verifica il post-processing."""
    if not oof_dict:
        raise ValueError("Nessun array OOF disponibile per costruire l'ensemble.")

    model_names = sorted(oof_dict.keys())
    cal_oof_dict: dict[str, np.ndarray] = {}
    temperatures: dict[str, float] = {}

    for name in model_names:
        cal_oof, full_t, _ = fit_nested_oof_temperatures(oof_dict[name], y_true, splits)
        cal_oof_dict[name] = cal_oof
        temperatures[name] = full_t

    # Confronta candidati in Nested CV (Zero Leakage)
    candidates: dict[str, tuple[np.ndarray, str, dict[str, float]]] = {}

    # 1. Singolo modello migliore per Balanced Accuracy
    best_single = max(
        model_names,
        key=lambda m: float(balanced_accuracy_score(y_true, cal_oof_dict[m].argmax(1))),
    )
    candidates[f"single:{best_single}"] = (
        cal_oof_dict[best_single],
        "linear",
        {m: (1.0 if m == best_single else 0.0) for m in model_names},
    )

    # 2. Log-prob blend ottimizzato in Nested CV
    if len(model_names) > 1:
        for mode in ("logprob", "linear"):
            nested_p = np.zeros((len(y_true), len(classes)), dtype=np.float64)
            fold_weights = []
            for tr_idx, va_idx in splits:
                tr_sub = {m: cal_oof_dict[m][tr_idx] for m in model_names}
                va_sub = {m: cal_oof_dict[m][va_idx] for m in model_names}
                w_fold = _fit_simplex_weights(model_names, tr_sub, y_true[tr_idx], mode=mode)
                fold_weights.append(w_fold)
                nested_p[va_idx] = _combine_probs(model_names, va_sub, w_fold, mode=mode)
            mean_w = np.mean(fold_weights, axis=0)
            mean_w = mean_w / max(mean_w.sum(), 1e-12)
            candidates[f"nested_{mode}_blend"] = (
                nested_p,
                mode,
                {m: float(round(wi, 6)) for m, wi in zip(model_names, mean_w)},
            )

        # 3. Media uniforme in log-prob
        unif_w = np.ones(len(model_names), dtype=np.float64) / len(model_names)
        candidates["uniform_logprob_blend"] = (
            _combine_probs(model_names, cal_oof_dict, unif_w, mode="logprob"),
            "logprob",
            {m: float(round(wi, 6)) for m, wi in zip(model_names, unif_w)},
        )

    best_cand_name = None
    best_cand_ba = -1.0
    best_cand_ll = 1e9
    best_oof_probs = None
    best_mode = "logprob"
    best_weights: dict[str, float] = {}

    for cname, (cprobs, cmode, cweights) in candidates.items():
        m = evaluate_oof(y_true, cprobs, classes, name=cname)
        # Criterio: massimizza Balanced Accuracy; a parità (<5e-4), preferisce Log-Loss minore
        if (m["balanced_accuracy"] > best_cand_ba + 5e-4) or (
            abs(m["balanced_accuracy"] - best_cand_ba) <= 5e-4 and m["log_loss"] < best_cand_ll
        ):
            best_cand_name = cname
            best_cand_ba = m["balanced_accuracy"]
            best_cand_ll = m["log_loss"]
            best_oof_probs = cprobs
            best_mode = cmode
            best_weights = cweights

    assert best_oof_probs is not None

    # Verifica Nested CV per Class Multipliers
    _, mults, use_mults = optimize_class_multipliers_nested(best_oof_probs, y_true, splits)

    # Verifica OOF per Soft Sinkhorn (valutato per singolo validation fold)
    sinkhorn_oof = np.zeros_like(best_oof_probs)
    for _, va_idx in splits:
        sinkhorn_oof[va_idx] = soft_sinkhorn(best_oof_probs[va_idx], reg_tau=1.5, n_iters=15)
    raw_ba = float(balanced_accuracy_score(y_true, best_oof_probs.argmax(1)))
    sink_ba = float(balanced_accuracy_score(y_true, sinkhorn_oof.argmax(1)))
    use_sinkhorn = sink_ba > raw_ba + 0.002

    active_models = [m for m, w in best_weights.items() if w > 1e-4]
    norm_active_w = {m: best_weights[m] for m in active_models}
    w_tot = sum(norm_active_w.values())
    norm_active_w = {m: float(w / w_tot) for m, w in norm_active_w.items()}

    final_oof = sinkhorn_oof if use_sinkhorn else best_oof_probs
    if use_mults:
        final_metrics = evaluate_oof(
            y_true,
            normalize_probs(final_oof * mults),
            classes,
            name="ensemble_final",
        )
    else:
        final_metrics = evaluate_oof(y_true, final_oof, classes, name="ensemble_final")

    config = {
        "selected_strategy": best_cand_name,
        "combine_mode": best_mode,
        "models": active_models,
        "weights": norm_active_w,
        "temperatures": {m: float(round(temperatures[m], 6)) for m in active_models},
        "stages": {m: (model_stages or {}).get(m, "unknown") for m in active_models},
        "postprocess": {
            "use_soft_sinkhorn": bool(use_sinkhorn),
            "sinkhorn_reg_tau": 1.5,
            "sinkhorn_min_rows": 36,
            "use_class_multipliers": bool(use_mults),
            "class_multipliers": [float(round(x, 6)) for x in mults],
        },
        "oof_metrics": {
            "balanced_accuracy": final_metrics["balanced_accuracy"],
            "log_loss": final_metrics["log_loss"],
            "family_accuracy": final_metrics["family_accuracy"],
            "within_family_accuracy": final_metrics["within_family_accuracy"],
            "ece": final_metrics["ece"],
        },
    }
    return config, final_oof, final_metrics


def apply_ensemble_config(
    raw_probs_by_model: dict[str, np.ndarray],
    ensemble_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Applica calibrazione, blend e post-processing in inferenza su `test_df`."""
    active_models = ensemble_config["models"]
    missing = [m for m in active_models if m not in raw_probs_by_model]
    if missing:
        raise KeyError(f"Mancano le predizioni dei modelli richiesti dall'ensemble: {missing}")

    temps = ensemble_config["temperatures"]
    weights = ensemble_config["weights"]
    mode = ensemble_config.get("combine_mode", "logprob")

    scaled = {
        m: temperature_scale_probs(raw_probs_by_model[m], temps.get(m, 1.0))
        for m in active_models
    }
    w_arr = np.array([weights[m] for m in active_models], dtype=np.float64)
    blended = _combine_probs(active_models, scaled, w_arr, mode=mode)

    pp = ensemble_config.get("postprocess", {})
    if pp.get("use_soft_sinkhorn", False):
        blended = soft_sinkhorn(
            blended,
            reg_tau=float(pp.get("sinkhorn_reg_tau", 1.5)),
        )

    if pp.get("use_class_multipliers", False):
        mults = np.asarray(pp["class_multipliers"], dtype=np.float64)
        pred_idx = (blended * mults).argmax(axis=1)
    else:
        pred_idx = blended.argmax(axis=1)

    return pred_idx, blended


def validate_and_save_submission(
    test_df: pd.DataFrame,
    pred_labels: list[str] | np.ndarray,
    allowed_models: set[str],
    out_path: Path,
) -> pd.DataFrame:
    """Verifica lo schema ufficiale e salva `submission.parquet` in sicurezza."""
    submission = pd.DataFrame(
        {
            "id": test_df["id"].astype(str),
            "model": pd.Series(list(pred_labels), dtype="string"),
        }
    )

    assert list(submission.columns) == ["id", "model"], f"Colonne errate: {list(submission.columns)}"
    assert len(submission) == len(test_df), f"Righe errate: {len(submission)} != {len(test_df)}"
    assert int(submission.isna().sum().sum()) == 0, "Valori nulli trovati nella submission!"
    assert submission["id"].nunique() == len(test_df), "ID duplicati nella submission!"
    assert (submission["id"].to_numpy() == test_df["id"].astype(str).to_numpy()).all(), (
        "ID non allineati a test_df!"
    )
    bad = set(submission["model"].unique()) - allowed_models
    assert not bad, f"Etichette modello non valide trovate: {bad}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(out_path, index=False)

    reloaded = pd.read_parquet(out_path)
    assert len(reloaded) == len(test_df) and list(reloaded.columns) == ["id", "model"]
    return reloaded
