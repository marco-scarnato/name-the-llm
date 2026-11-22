"""Analisi esplorativa (EDA) per la competizione Kaggle 'Name That LLM'."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Backend non interattivo per salvare i grafici su file senza GUI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data")
OUT_DIR = Path("outputs/eda")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Regex di base per segmentazione in frasi, tokenizzazione parole e contrazioni inglesi
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
WORD_RE = re.compile(r"\b[A-Za-z0-9']+\b")
CONTRACTIONS_RE = re.compile(
    r"\b(?:don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|isn't|aren't|"
    r"wasn't|weren't|haven't|hasn't|hadn't|it's|that's|there's|what's|who's|"
    r"we're|they're|you're|i'm|we've|they've|you've|we'll|they'll|you'll)\b",
    re.IGNORECASE,
)


def extract_quick_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Estrae un set compatto di metriche stilometriche per ogni testo del DataFrame.

    Args:
        df: DataFrame contenente almeno la colonna ``text``.

    Returns:
        DataFrame con una riga per testo e 23 colonne numeriche (lunghezze,
        variabilità delle frasi, Type-Token Ratio, conteggi/tassi di punteggiatura,
        virgolette curve/dritte, contrazioni, caratteri non-ASCII e pattern retorici).
    """
    rows = []
    for text in df["text"]:
        n_char = len(text)
        words = WORD_RE.findall(text)
        n_words = max(len(words), 1)  # Evita divisioni per zero su testi vuoti
        sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
        sent_lens = [len(WORD_RE.findall(s)) for s in sents] or [n_words]
        lower_words = [w.lower() for w in words]
        unique_words = set(lower_words)

        rows.append(
            {
                "char_len": n_char,
                "word_count": n_words,
                "sent_count": len(sents),
                "avg_sent_words": float(np.mean(sent_lens)),
                "std_sent_words": float(np.std(sent_lens)),
                "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
                "ttr": len(unique_words) / n_words,
                "em_dash": text.count("—"),
                "spaced_em_dash": text.count(" — "),
                "unspaced_em_dash": text.count("—") - text.count(" — "),
                "en_dash": text.count("–"),
                "hyphen": text.count("-"),
                "colon": text.count(":"),
                "semicolon": text.count(";"),
                "comma_per_100w": 100.0 * text.count(",") / n_words,
                "parens": text.count("("),
                "curly_quotes": sum(text.count(c) for c in "“”‘’"),
                "straight_quotes": text.count('"') + text.count("'"),
                "contractions": len(CONTRACTIONS_RE.findall(text)),
                "non_ascii": sum(ord(c) > 127 for c in text),
                "question_mark": text.count("?"),
                "exclamation": text.count("!"),
                "not_just_but": int(bool(re.search(r"\bnot (?:just|only|merely)\b", text, re.I))),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Esegue l'EDA completa su train, test e sample submission, salvando report e heatmap.

    Passaggi eseguiti:
        1. Carica ``train.csv``, ``test.csv`` e ``sample_submission.parquet`` da ``data/``.
        2. Verifica integrità dei dati (valori nulli, duplicati, copertura di ``prompt_id``).
        3. Calcola la similarità coseno TF-IDF tra ``test.csv`` e ``train.csv`` per
           verificare se i prompt di test siano disgiunti da quelli di training.
        4. Aggrega le medie stilometriche per ciascuno dei 18 modelli.
        5. Salva ``outputs/eda/stylometry_heatmap.png`` (z-score) e ``outputs/eda/summary.json``.
    """
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sample_sub = pd.read_parquet(DATA_DIR / "sample_submission.parquet")

    print("=== SHAPES & COLUMNS ===")
    print(f"train: {train.shape} | cols={list(train.columns)}")
    print(f"test : {test.shape} | cols={list(test.columns)}")
    print(f"sample_sub: {sample_sub.shape} | dtypes={sample_sub.dtypes.to_dict()}")
    print(sample_sub.head())

    print("\n=== INTEGRITY ===")
    print("train nulls:", train.isna().sum().to_dict())
    print("train unique texts:", train["text"].nunique(), "/", len(train))
    print("train unique prompts:", train["prompt_id"].nunique())
    print("train unique models:", train["model"].nunique())

    # Controlla quali prompt non hanno tutte le 18 risposte dei modelli
    prompt_counts = train.groupby("prompt_id")["model"].count()
    incomplete = prompt_counts[prompt_counts < 18]
    print("Incomplete prompts (<18 models):", incomplete.to_dict())
    for pid in incomplete.index:
        present = set(train.loc[train["prompt_id"] == pid, "model"])
        missing = sorted(set(train["model"].unique()) - present)
        print(f"  Prompt {pid} missing: {missing}")

    # Verifica l'assenza di coppie duplicate (prompt_id, model)
    dup_pm = train.duplicated(subset=["prompt_id", "model"]).sum()
    print("Duplicate (prompt_id, model) pairs:", dup_pm)

    # Misura la sovrapposizione lessicale tra i testi di test e quelli di train
    vec = TfidfVectorizer(max_features=10000, stop_words="english")
    X_tr = vec.fit_transform(train["text"])
    X_te = vec.transform(test["text"])
    sims = cosine_similarity(X_te, X_tr)
    print("\n=== TEST vs TRAIN TOP-1 COSINE SIMILARITY ===")
    for i, row in test.iterrows():
        j = int(np.argmax(sims[i]))
        print(
            f"  test[{i}] id={row['id']} | max_sim={sims[i, j]:.3f} "
            f"| nearest train prompt={train.loc[j, 'prompt_id']} ({train.loc[j, 'model']})"
        )

    # Calcola la media delle metriche stilometriche per ciascun modello LLM
    sig = extract_quick_signals(train)
    sig["model"] = train["model"].values

    summary_cols = [
        "char_len",
        "word_count",
        "sent_count",
        "avg_sent_words",
        "ttr",
        "em_dash",
        "spaced_em_dash",
        "unspaced_em_dash",
        "en_dash",
        "colon",
        "semicolon",
        "comma_per_100w",
        "parens",
        "curly_quotes",
        "straight_quotes",
        "contractions",
        "non_ascii",
        "not_just_but",
    ]
    model_means = sig.groupby("model")[summary_cols].mean().round(2)
    print("\n=== STYLOMETRIC MEANS BY MODEL ===")
    print(model_means.to_string())

    # Standardizza ogni colonna (z-score tra i 18 modelli) per rendere confrontabili le scale nella heatmap
    z = (model_means - model_means.mean()) / (model_means.std() + 1e-9)
    plt.figure(figsize=(14, 8))
    sns.heatmap(z, cmap="coolwarm", center=0, linewidths=0.4)
    plt.title("Stylometric Z-Score Fingerprint by Model (Name That LLM)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stylometry_heatmap.png", dpi=150)
    plt.close()

    # Esporta il riepilogo strutturato in JSON per consultazione rapida
    summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "sample_sub_columns": list(sample_sub.columns),
        "sample_sub_dtypes": {k: str(v) for k, v in sample_sub.dtypes.items()},
        "n_models": int(train["model"].nunique()),
        "models": sorted(train["model"].unique().tolist()),
        "n_prompts": int(train["prompt_id"].nunique()),
        "incomplete_prompts": incomplete.to_dict(),
        "test_max_train_sim": [float(sims[i].max()) for i in range(len(test))],
        "model_means": model_means.to_dict(orient="index"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EDA outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
