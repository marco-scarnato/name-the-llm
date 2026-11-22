"""Benchmark locale 5-fold GroupKFold(prompt_id) per Kaggle 'Name That LLM'."""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")  # Backend non interattivo per il salvataggio della matrice di confusione
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

from features import extract_stylometric_features

warnings.filterwarnings("ignore")

DATA_DIR = Path("data")
OUT_DIR = Path("outputs/baseline")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_family(model_name: str) -> str:
    """Mappa il nome di uno dei 18 modelli nella rispettiva famiglia di appartenenza.

    Args:
        model_name: Etichetta esatta del modello (es. ``claude-opus-5``).

    Returns:
        Nome della famiglia (``anthropic``, ``google``, ``openai``, ``zai``,
        ``moonshot``, ``qwen`` oppure ``other``).
    """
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


def build_tfidf_views() -> list[tuple[str, TfidfVectorizer, float]]:
    """Costruisce 4 viste TF-IDF complementari per l'attribuzione stilistica.

    Le viste combinano n-grammi di parole (minuscole e con punteggiatura case-sensitive)
    e n-grammi di caratteri (globali e ai bordi di parola), ciascuna con il proprio peso.

    Returns:
        Lista di tuple ``(nome_vista, TfidfVectorizer, peso_moltiplicativo)``.
    """
    return [
        (
            "word_lower",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                lowercase=True,
                token_pattern=r"(?u)\b\w+\b",
                max_features=80000,
                dtype=np.float32,
            ),
            1.0,
        ),
        (
            "word_punct_cased",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.98,
                sublinear_tf=True,
                lowercase=False,
                token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                max_features=100000,
                dtype=np.float32,
            ),
            1.15,
        ),
        (
            "char_cased",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                min_df=3,
                max_df=0.98,
                sublinear_tf=True,
                lowercase=False,
                max_features=150000,
                dtype=np.float32,
            ),
            1.25,
        ),
        (
            "char_wb",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_df=0.95,
                sublinear_tf=True,
                lowercase=True,
                max_features=80000,
                dtype=np.float32,
            ),
            0.9,
        ),
    ]


def fit_transform_views(
    train_texts: pd.Series,
    val_texts: pd.Series,
) -> tuple[csr_matrix, csr_matrix]:
    """Adatta le 4 viste TF-IDF sul solo fold di training e le applica a train e validation.

    Args:
        train_texts: Serie di testi appartenenti al fold di training.
        val_texts: Serie di testi appartenenti al fold di validation.

    Returns:
        Tupla ``(X_tr_tfidf, X_va_tfidf)`` di matrici sparse CSR pesate e concatenate.
    """
    tr_parts, va_parts = [], []
    for _, vec, weight in build_tfidf_views():
        X_tr = vec.fit_transform(train_texts) * np.float32(weight)
        X_va = vec.transform(val_texts) * np.float32(weight)
        tr_parts.append(X_tr)
        va_parts.append(X_va)
    return hstack(tr_parts).tocsr(), hstack(va_parts).tocsr()


def temperature_softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Converte margini/punteggi grezzi in probabilità tramite softmax con temperatura.

    Args:
        logits: Array 2D di forma ``(n_samples, n_classes)``.
        temp: Fattore di scala della temperatura (valori < 1 rendono la distribuzione più netta).

    Returns:
        Array 2D di probabilità normalizzate per riga.
    """
    return softmax(logits / temp, axis=1)


def fit_predict_dual_ridge(
    X_tr_tfidf: csr_matrix,
    X_va_tfidf: csr_matrix,
    X_tr_st: np.ndarray,
    X_va_st: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    st_scale: float = 0.08,
    alpha: float = 1.5,
) -> np.ndarray:
    """Risolve la Ridge Classification in forma duale esatta tramite kernel lineare.

    Sfrutta il fatto che il numero di campioni di training (~2.160) è molto inferiore
    alla dimensionalità delle feature (~410k), riducendo la risoluzione a un sistema
    lineare denso ``N x N``.

    Args:
        X_tr_tfidf: Matrice sparsa TF-IDF di training.
        X_va_tfidf: Matrice sparsa TF-IDF di validation.
        X_tr_st: Feature stilometriche standardizzate di training.
        X_va_st: Feature stilometriche standardizzate di validation.
        y_tr: Etichette intere di training.
        n_classes: Numero totale di classi (18).
        st_scale: Fattore di bilanciamento della norma del blocco stilometrico.
        alpha: Parametro di regolarizzazione L2 della Ridge.

    Returns:
        Punteggi continui su validation di forma ``(n_val, n_classes)``.
    """
    tr_st64 = X_tr_st.astype(np.float64)
    va_st64 = X_va_st.astype(np.float64)

    # Kernel lineare totale = somma dei prodotti scalari del blocco TF-IDF e di quello stilometrico
    K_tr = (X_tr_tfidf @ X_tr_tfidf.T).toarray().astype(np.float64) + (st_scale ** 2) * (tr_st64 @ tr_st64.T)
    K_va = (X_va_tfidf @ X_tr_tfidf.T).toarray().astype(np.float64) + (st_scale ** 2) * (va_st64 @ tr_st64.T)

    Y_oh = np.eye(n_classes, dtype=np.float64)[y_tr]
    dual_w = np.linalg.solve(K_tr + alpha * np.eye(len(y_tr), dtype=np.float64), Y_oh)
    return K_va @ dual_w


def main() -> None:
    """Esegue il benchmark completo 5-fold GroupKFold(prompt_id) e salva l'error analysis.

    Flusso operativo:
        1. Carica ``data/train.csv`` ed estrae le 198 feature stilometriche.
        2. Esegue 5 fold raggruppati per ``prompt_id`` addestrando 5 modelli diversi
           (LogisticRegression, LinearSVC, Dual Ridge, ComplementNB, LightGBM).
        3. Valuta i singoli modelli e 3 blend pesati tramite Balanced Accuracy OOF.
        4. Calcola accuracy per famiglia, quota di errori intra-famiglia, recall per classe
           e coppie di confusione principali, salvando ``cv_results.json`` e ``confusion_matrix.png``
           in ``outputs/baseline/``.
    """
    t0 = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    le = LabelEncoder()
    y = le.fit_transform(train["model"].values)
    classes = list(le.classes_)
    n_classes = len(classes)
    groups = train["prompt_id"].values

    print(
        f"Loaded train: {train.shape}, {n_classes} classes, {len(np.unique(groups))} prompt groups",
        flush=True,
    )

    t_feat = time.time()
    stylo_df = extract_stylometric_features(train["text"])
    X_stylo_all = stylo_df.values.astype(np.float32)
    print(
        f"Extracted {X_stylo_all.shape[1]} stylometric features in {time.time() - t_feat:.2f}s",
        flush=True,
    )

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(train, y, groups))

    model_names = [
        "tfidf_stylo_logreg",
        "tfidf_stylo_lsvc",
        "tfidf_stylo_ridge",
        "tfidf_cnb",
        "stylo_lgbm",
    ]
    oof_probs = {m: np.zeros((len(train), n_classes), dtype=np.float64) for m in model_names}

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        tf0 = time.time()
        tr_texts = train["text"].iloc[tr_idx]
        va_texts = train["text"].iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Garantisce l'assenza di prompt condivisi tra training e validation
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx]))

        X_tr_tfidf, X_va_tfidf = fit_transform_views(tr_texts, va_texts)

        # Standardizzazione e clipping stilometrico fittati solo sul fold di training
        scaler = StandardScaler()
        X_tr_st = np.clip(scaler.fit_transform(X_stylo_all[tr_idx]), -6.0, 6.0).astype(np.float32)
        X_va_st = np.clip(scaler.transform(X_stylo_all[va_idx]), -6.0, 6.0).astype(np.float32)

        # Scala il blocco denso per bilanciarne il contributo rispetto alle matrici TF-IDF
        st_scale = np.float32(0.08)
        X_tr_comb = hstack([X_tr_tfidf, csr_matrix(X_tr_st * st_scale)]).tocsr()
        X_va_comb = hstack([X_va_tfidf, csr_matrix(X_va_st * st_scale)]).tocsr()

        # 1. Logistic Regression su TF-IDF + stilometria
        lr_comb = LogisticRegression(C=6.0, max_iter=500, solver="lbfgs")
        lr_comb.fit(X_tr_comb, y_tr)
        oof_probs["tfidf_stylo_logreg"][va_idx] = lr_comb.predict_proba(X_va_comb)

        # 2. LinearSVC su TF-IDF + stilometria (margini convertiti con softmax calibrata)
        lsvc = LinearSVC(C=0.6, dual="auto", max_iter=2000, random_state=42)
        lsvc.fit(X_tr_comb, y_tr)
        oof_probs["tfidf_stylo_lsvc"][va_idx] = temperature_softmax(
            lsvc.decision_function(X_va_comb), temp=0.35
        )

        # 3. Dual Ridge esatta su TF-IDF + stilometria
        ridge_scores = fit_predict_dual_ridge(
            X_tr_tfidf, X_va_tfidf, X_tr_st, X_va_st, y_tr, n_classes, st_scale=0.08, alpha=1.5
        )
        oof_probs["tfidf_stylo_ridge"][va_idx] = temperature_softmax(ridge_scores, temp=0.18)

        # 4. Complement Naive Bayes sul solo blocco TF-IDF (richiede valori non negativi)
        cnb = ComplementNB(alpha=0.15)
        cnb.fit(X_tr_tfidf, y_tr)
        oof_probs["tfidf_cnb"][va_idx] = cnb.predict_proba(X_va_tfidf)

        # 5. LightGBM sulle sole 198 feature stilometriche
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
        oof_probs["stylo_lgbm"][va_idx] = gbm.predict_proba(X_stylo_all[va_idx])

        fold_msg = " | ".join(
            f"{m}={balanced_accuracy_score(y_va, oof_probs[m][va_idx].argmax(1)):.4f}"
            for m in model_names
        )
        print(f"Fold {fold}/5 ({time.time() - tf0:.1f}s): {fold_msg}", flush=True)

    print("\n=== 5-FOLD GROUPKFOLD (prompt_id) OOF BALANCED ACCURACY ===", flush=True)
    results = {}
    for m in model_names:
        preds = oof_probs[m].argmax(1)
        ba = float(balanced_accuracy_score(y, preds))
        results[m] = ba
        print(f"  {m:22s}: {ba:.5f}", flush=True)

    blend_specs = {
        "blend_linear_only": {
            "tfidf_stylo_logreg": 0.40,
            "tfidf_stylo_lsvc": 0.40,
            "tfidf_stylo_ridge": 0.20,
        },
        "blend_linear_lgbm": {
            "tfidf_stylo_logreg": 0.35,
            "tfidf_stylo_lsvc": 0.35,
            "tfidf_stylo_ridge": 0.15,
            "stylo_lgbm": 0.15,
        },
        "blend_all_diverse": {
            "tfidf_stylo_logreg": 0.30,
            "tfidf_stylo_lsvc": 0.35,
            "tfidf_stylo_ridge": 0.15,
            "stylo_lgbm": 0.15,
            "tfidf_cnb": 0.05,
        },
    }

    print("\n=== ENSEMBLE CANDIDATES (OOF BALANCED ACCURACY) ===", flush=True)
    best_name, best_ba, best_probs, best_weights = None, -1.0, None, None
    for bname, weights in blend_specs.items():
        probs = sum(w * oof_probs[m] for m, w in weights.items())
        ba = float(balanced_accuracy_score(y, probs.argmax(1)))
        results[bname] = ba
        print(f"  {bname:22s}: {ba:.5f}  weights={weights}", flush=True)
        if ba > best_ba:
            best_name, best_ba, best_probs, best_weights = bname, ba, probs, weights

    best_preds = best_probs.argmax(1)

    # Scomposizione degli errori tra famiglie diverse e modelli fratelli della stessa famiglia
    true_fam = [get_family(classes[i]) for i in y]
    pred_fam = [get_family(classes[i]) for i in best_preds]
    fam_acc = float(np.mean([a == b for a, b in zip(true_fam, pred_fam)]))
    exact_acc = float(np.mean(y == best_preds))
    within_fam_errors = sum(
        (a == b) and (yi != pi)
        for a, b, yi, pi in zip(true_fam, pred_fam, y, best_preds)
    )
    total_errors = int(np.sum(y != best_preds))

    print(f"\n=== BEST MODEL ERROR ANALYSIS: {best_name} (BA={best_ba:.5f}) ===", flush=True)
    print(f"Exact accuracy      : {exact_acc:.4f}", flush=True)
    print(f"Family-level acc    : {fam_acc:.4f}", flush=True)
    print(
        f"Within-family errors: {within_fam_errors} / {total_errors} "
        f"({100.0 * within_fam_errors / max(total_errors, 1):.1f}% of all errors)",
        flush=True,
    )

    recalls = recall_score(y, best_preds, average=None)
    per_class = sorted(zip(classes, recalls), key=lambda x: x[1])
    print("\nPer-class recall (worst -> best):", flush=True)
    for cls, rec in per_class:
        print(f"  {cls:24s}: {rec:.4f}", flush=True)

    cm = confusion_matrix(y, best_preds)
    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), classes[i], classes[j]))
    pairs.sort(reverse=True)

    plt.figure(figsize=(13, 11))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=False,
    )
    plt.title(f"OOF Confusion Matrix — {best_name} (Balanced Acc = {best_ba:.4f})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    payload = {
        "cv_scores": results,
        "best_model": best_name,
        "best_weights": best_weights,
        "best_balanced_accuracy": best_ba,
        "family_accuracy": fam_acc,
        "within_family_error_share": within_fam_errors / max(total_errors, 1),
        "per_class_recall": {c: float(r) for c, r in zip(classes, recalls)},
        "top_confusions": [
            {"count": c, "true": t, "pred": p} for c, t, p in pairs[:20]
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "cv_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time() - t0:.1f}s. Saved results to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
