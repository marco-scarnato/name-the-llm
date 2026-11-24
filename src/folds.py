"""Gestione canonica e anti-leakage dei 5 fold (StratifiedGroupKFold su prompt_id)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

try:
    from .env import ProjectEnv
except ImportError:
    from env import ProjectEnv


N_SPLITS = 5
RANDOM_STATE = 42


def validate_folds_df(folds_df: pd.DataFrame, train_df: pd.DataFrame, classes: list[str]) -> None:
    """Verifica allineamento 1:1 con train.csv e assenza totale di topic leakage tra fold."""
    required_cols = ["id", "prompt_id", "model", "target", "fold"]
    if list(folds_df.columns) != required_cols:
        raise ValueError(f"Colonne folds.csv errate: {list(folds_df.columns)} != {required_cols}")
    if len(folds_df) != len(train_df):
        raise ValueError(f"Lunghezza folds.csv errata: {len(folds_df)} != {len(train_df)}")
    if not (folds_df["id"].astype(str).values == train_df["id"].astype(str).values).all():
        raise ValueError("Ordine o valori di 'id' in folds.csv non allineati con train.csv")
    if not (folds_df["model"].astype(str).values == train_df["model"].astype(str).values).all():
        raise ValueError("Etichette 'model' in folds.csv non allineate con train.csv")

    prompt_folds = folds_df.groupby("prompt_id")["fold"].nunique()
    if int(prompt_folds.max()) > 1:
        leaked = prompt_folds[prompt_folds > 1].index.tolist()
        raise ValueError(f"Topic leakage rilevato su prompt_id: {leaked[:5]}")

    expected_targets = np.array([classes.index(m) for m in train_df["model"]], dtype=np.int64)
    if not np.array_equal(folds_df["target"].to_numpy(dtype=np.int64), expected_targets):
        raise ValueError("Colonna 'target' non coerente con classes.json")

    for fold in range(N_SPLITS):
        va_mask = folds_df["fold"].to_numpy() == fold
        if va_mask.sum() == 0:
            raise ValueError(f"Fold {fold} vuoto!")
        tr_prompts = set(folds_df.loc[~va_mask, "prompt_id"])
        va_prompts = set(folds_df.loc[va_mask, "prompt_id"])
        if not tr_prompts.isdisjoint(va_prompts):
            raise ValueError(f"Fold {fold} condivide prompt_id tra train e validation")


def load_or_create_folds(
    train_df: pd.DataFrame,
    env: Optional[ProjectEnv] = None,
    force_recreate: bool = False,
) -> tuple[pd.DataFrame, list[tuple[np.ndarray, np.ndarray]], list[str]]:
    """Carica `artifacts/folds.csv` e `classes.json`, oppure li genera in modo deterministico."""
    folds_existing = None if (env is None or force_recreate) else env.resolve_artifact("folds.csv")
    classes_existing = None if (env is None or force_recreate) else env.resolve_artifact("classes.json")

    if classes_existing is not None:
        classes = json.loads(classes_existing.read_text(encoding="utf-8"))
        expected = sorted(train_df["model"].unique().tolist())
        if sorted(classes) != expected:
            raise ValueError(f"classes.json non coincide con le classi di train.csv: {classes} vs {expected}")
    else:
        classes = sorted(train_df["model"].unique().tolist())
        if env is not None:
            (env.artifacts_dir / "classes.json").write_text(
                json.dumps(classes, indent=2), encoding="utf-8"
            )

    class_to_idx = {c: i for i, c in enumerate(classes)}

    if folds_existing is not None:
        folds_df = pd.read_csv(folds_existing)
        validate_folds_df(folds_df, train_df, classes)
    else:
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        fold_ids = np.full(len(train_df), -1, dtype=np.int64)
        for fold, (_, va_idx) in enumerate(
            sgkf.split(train_df, train_df["model"], train_df["prompt_id"])
        ):
            fold_ids[va_idx] = fold

        folds_df = pd.DataFrame(
            {
                "id": train_df["id"].astype(str),
                "prompt_id": train_df["prompt_id"].astype(str),
                "model": train_df["model"].astype(str),
                "target": [class_to_idx[m] for m in train_df["model"]],
                "fold": fold_ids,
            }
        )
        validate_folds_df(folds_df, train_df, classes)
        if env is not None:
            folds_df.to_csv(env.artifacts_dir / "folds.csv", index=False)

    fold_col = folds_df["fold"].to_numpy(dtype=np.int64)
    splits = [
        (np.where(fold_col != f)[0], np.where(fold_col == f)[0])
        for f in range(N_SPLITS)
    ]
    return folds_df, splits, classes
