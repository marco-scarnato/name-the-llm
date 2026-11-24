"""Evolutiva 1: Baseline Multi-Vista (4 TF-IDF + 198 feature stilometriche) sui 5 fold canonici."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from .env import ProjectEnv
    from .evaluation import evaluate_oof, save_oof_prediction
    from .features import extract_stylometric_features
    from .train_baseline import build_tfidf_views, temperature_softmax
except ImportError:
    from env import ProjectEnv
    from evaluation import evaluate_oof, save_oof_prediction
    from features import extract_stylometric_features
    from train_baseline import build_tfidf_views, temperature_softmax


STAGE_NAME = "e1_baseline"
E1_MODELS = [
    "e1_tfidf_stylo_logreg",
    "e1_tfidf_stylo_lsvc",
    "e1_tfidf_stylo_ridge",
    "e1_tfidf_cnb",
    "e1_stylo_lgbm",
]
ST_SCALE = 0.08


def _fit_dual_ridge_weights(
    X_tr_tfidf: csr_matrix,
    X_tr_st: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    st_scale: float = ST_SCALE,
    alpha: float = 1.5,
) -> np.ndarray:
    """Calcola i pesi duali esatti della Ridge Classification (kernel lineare N x N)."""
    tr_st64 = X_tr_st.astype(np.float64)
    k_tr = (X_tr_tfidf @ X_tr_tfidf.T).toarray().astype(np.float64) + (st_scale**2) * (
        tr_st64 @ tr_st64.T
    )
    y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    return np.linalg.solve(k_tr + alpha * np.eye(len(y_tr), dtype=np.float64), y_oh)


def _predict_dual_ridge_from_weights(
    X_eval_tfidf: csr_matrix,
    X_eval_st: np.ndarray,
    X_tr_tfidf: csr_matrix,
    X_tr_st: np.ndarray,
    dual_w: np.ndarray,
    st_scale: float = ST_SCALE,
) -> np.ndarray:
    """Predice i punteggi Ridge proiettando nel primal-dual senza allocare matrici N_eval x N_tr."""
    w_tfidf = (X_tr_tfidf.T @ dual_w).astype(np.float64)
    w_st = (st_scale**2) * (X_tr_st.astype(np.float64).T @ dual_w)
    return X_eval_tfidf @ w_tfidf + X_eval_st.astype(np.float64) @ w_st


def run_e1_baseline(
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    env: ProjectEnv,
    active_folds: Optional[Iterable[int]] = None,
    save_models: bool = True,
) -> dict[str, Any]:
    """Addestra i 5 modelli E1 sui fold canonici StratifiedGroupKFold e salva OOF e bundle."""
    t0 = time.time()
    texts = train_df["text"].fillna("").astype(str)
    y = folds_df["target"].to_numpy(dtype=np.int64)
    n_classes = len(classes)
    selected_folds = sorted(set(range(len(splits)) if active_folds is None else active_folds))
    is_full_cv = selected_folds == list(range(len(splits)))

    print(f"[{STAGE_NAME}] Estrazione 198 feature stilometriche su {len(texts)} testi...", flush=True)
    X_stylo_all = extract_stylometric_features(texts).to_numpy(dtype=np.float32)

    oof_probs = {m: np.zeros((len(train_df), n_classes), dtype=np.float64) for m in E1_MODELS}
    fold_artifacts: dict[int, dict[str, Any]] = {}

    for fold in selected_folds:
        tf0 = time.time()
        tr_idx, va_idx = splits[fold]
        tr_texts = texts.iloc[tr_idx]
        va_texts = texts.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Fit 4 viste TF-IDF sul solo training fold
        fitted_views = []
        tr_parts, va_parts = [], []
        for view_name, vec, weight in build_tfidf_views():
            X_tr_v = vec.fit_transform(tr_texts) * np.float32(weight)
            X_va_v = vec.transform(va_texts) * np.float32(weight)
            fitted_views.append((view_name, vec, float(weight)))
            tr_parts.append(X_tr_v)
            va_parts.append(X_va_v)
        X_tr_tfidf = hstack(tr_parts).tocsr()
        X_va_tfidf = hstack(va_parts).tocsr()

        # Fit scaler stilometrico sul solo training fold
        scaler = StandardScaler()
        X_tr_st = np.clip(scaler.fit_transform(X_stylo_all[tr_idx]), -6.0, 6.0).astype(np.float32)
        X_va_st = np.clip(scaler.transform(X_stylo_all[va_idx]), -6.0, 6.0).astype(np.float32)

        st_scale = np.float32(ST_SCALE)
        X_tr_comb = hstack([X_tr_tfidf, csr_matrix(X_tr_st * st_scale)]).tocsr()
        X_va_comb = hstack([X_va_tfidf, csr_matrix(X_va_st * st_scale)]).tocsr()

        # 1. Logistic Regression (multinomial)
        lr = LogisticRegression(C=6.0, max_iter=500, solver="lbfgs", random_state=42)
        lr.fit(X_tr_comb, y_tr)
        oof_probs["e1_tfidf_stylo_logreg"][va_idx] = lr.predict_proba(X_va_comb)

        # 2. LinearSVC + temperature softmax
        lsvc = LinearSVC(C=0.6, dual="auto", max_iter=2000, random_state=42)
        lsvc.fit(X_tr_comb, y_tr)
        oof_probs["e1_tfidf_stylo_lsvc"][va_idx] = temperature_softmax(
            lsvc.decision_function(X_va_comb), temp=0.35
        )

        # 3. Exact Dual Ridge + temperature softmax
        dual_w = _fit_dual_ridge_weights(X_tr_tfidf, X_tr_st, y_tr, n_classes)
        ridge_scores = _predict_dual_ridge_from_weights(
            X_va_tfidf, X_va_st, X_tr_tfidf, X_tr_st, dual_w
        )
        oof_probs["e1_tfidf_stylo_ridge"][va_idx] = temperature_softmax(ridge_scores, temp=0.18)

        # 4. Complement Naive Bayes sul solo TF-IDF
        cnb = ComplementNB(alpha=0.15)
        cnb.fit(X_tr_tfidf, y_tr)
        oof_probs["e1_tfidf_cnb"][va_idx] = cnb.predict_proba(X_va_tfidf)

        # 5. LightGBM sulle sole 198 feature stilometriche grezze
        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            max_bin=63,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.6,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=42 + fold,
            n_jobs=4,
            verbose=-1,
        )
        gbm.fit(X_stylo_all[tr_idx], y_tr)
        oof_probs["e1_stylo_lgbm"][va_idx] = gbm.predict_proba(X_stylo_all[va_idx])

        # Compatta i coefficienti per ridurre il peso del bundle su disco senza alterare l'inferenza
        lr.coef_ = lr.coef_.astype(np.float32)
        lr.intercept_ = lr.intercept_.astype(np.float32)
        lsvc.coef_ = lsvc.coef_.astype(np.float32)
        lsvc.intercept_ = lsvc.intercept_.astype(np.float32)
        cnb.feature_log_prob_ = cnb.feature_log_prob_.astype(np.float32)
        cnb.feature_count_ = np.empty((0, 0), dtype=np.float32)
        ridge_w_tfidf = (X_tr_tfidf.T @ dual_w).astype(np.float32)
        ridge_w_st = ((float(ST_SCALE) ** 2) * (X_tr_st.astype(np.float64).T @ dual_w)).astype(np.float32)

        fold_artifacts[fold] = {
            "tfidf_views": fitted_views,
            "scaler": scaler,
            "st_scale": float(ST_SCALE),
            "logreg": lr,
            "lsvc": lsvc,
            "ridge_w_tfidf": ridge_w_tfidf,
            "ridge_w_st": ridge_w_st,
            "cnb": cnb,
            "lgbm": gbm,
        }

        fold_summary = " | ".join(
            f"{m.replace('e1_', '')}={evaluate_oof(y_va, oof_probs[m][va_idx], classes)['balanced_accuracy']:.4f}"
            for m in E1_MODELS
        )
        print(f"  Fold {fold} ({time.time() - tf0:.1f}s): {fold_summary}", flush=True)

    metrics_by_model: dict[str, Any] = {}
    if is_full_cv:
        for m in E1_MODELS:
            metrics_by_model[m] = save_oof_prediction(
                model_name=m,
                probs=oof_probs[m],
                y_true=y,
                classes=classes,
                env=env,
                stage=STAGE_NAME,
            )
    else:
        va_all = np.concatenate([splits[f][1] for f in selected_folds])
        for m in E1_MODELS:
            metrics_by_model[m] = evaluate_oof(y[va_all], oof_probs[m][va_all], classes, name=m)

    bundle_path: Optional[Path] = None
    if save_models:
        bundle = {
            "stage": STAGE_NAME,
            "classes": classes,
            "folds": selected_folds,
            "fold_artifacts": fold_artifacts,
        }
        bundle_path = env.artifacts_dir / "models" / f"{STAGE_NAME}.joblib"
        joblib.dump(bundle, bundle_path, compress=3)
        size_mb = bundle_path.stat().st_size / (1024**2)
        print(f"[{STAGE_NAME}] Salvato bundle modelli in {bundle_path} ({size_mb:.1f} MB)", flush=True)

    return {
        "stage": STAGE_NAME,
        "is_full_cv": is_full_cv,
        "elapsed_sec": round(time.time() - t0, 1),
        "metrics": metrics_by_model,
        "bundle_path": str(bundle_path) if bundle_path else None,
    }


def predict_e1_baseline(
    texts: Iterable[str],
    bundle: dict[str, Any],
    requested_models: Optional[list[str]] = None,
) -> dict[str, np.ndarray]:
    """Esegue inferenza media sui fold salvati in `e1_baseline.joblib` per i modelli richiesti."""
    text_series = pd.Series(list(texts), dtype="string").fillna("").astype(str)
    n_samples = len(text_series)
    n_classes = len(bundle["classes"])
    models_to_run = [m for m in (requested_models or E1_MODELS) if m in E1_MODELS]
    if not models_to_run:
        return {}

    X_stylo = extract_stylometric_features(text_series).to_numpy(dtype=np.float32)
    fold_ids = sorted(bundle["fold_artifacts"].keys())
    accum = {m: np.zeros((n_samples, n_classes), dtype=np.float64) for m in models_to_run}

    for fold in fold_ids:
        fa = bundle["fold_artifacts"][fold]
        tfidf_parts = [vec.transform(text_series) * np.float32(w) for _, vec, w in fa["tfidf_views"]]
        X_tfidf = hstack(tfidf_parts).tocsr()
        X_st = np.clip(fa["scaler"].transform(X_stylo), -6.0, 6.0).astype(np.float32)
        X_comb = hstack([X_tfidf, csr_matrix(X_st * np.float32(fa["st_scale"]))]).tocsr()

        if "e1_tfidf_stylo_logreg" in accum:
            accum["e1_tfidf_stylo_logreg"] += fa["logreg"].predict_proba(X_comb)
        if "e1_tfidf_stylo_lsvc" in accum:
            accum["e1_tfidf_stylo_lsvc"] += temperature_softmax(
                fa["lsvc"].decision_function(X_comb), temp=0.35
            )
        if "e1_tfidf_stylo_ridge" in accum:
            r_scores = (
                X_tfidf @ fa["ridge_w_tfidf"]
                + X_st @ fa["ridge_w_st"]
            ).astype(np.float64)
            accum["e1_tfidf_stylo_ridge"] += temperature_softmax(r_scores, temp=0.18)
        if "e1_tfidf_cnb" in accum:
            accum["e1_tfidf_cnb"] += fa["cnb"].predict_proba(X_tfidf)
        if "e1_stylo_lgbm" in accum:
            accum["e1_stylo_lgbm"] += fa["lgbm"].predict_proba(X_stylo)

    n_folds = float(len(fold_ids))
    return {m: p / n_folds for m, p in accum.items()}
