"""Dispatcher modulare delle evolutive e calcolo dello Stacking Livello 2."""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

try:
    from .env import ProjectEnv
    from .evaluation import load_all_oofs, save_oof_prediction, update_experiments_log
    from .postprocess import fit_calibrated_ensemble
    from .stage_baseline import run_e1_baseline
except ImportError:
    from env import ProjectEnv
    from evaluation import load_all_oofs, save_oof_prediction, update_experiments_log
    from postprocess import fit_calibrated_ensemble
    from stage_baseline import run_e1_baseline


EVOLUTIVE_ROADMAP = {
    "e1_baseline": "Evolutiva 1 — Baseline Multi-Vista (TF-IDF 4 viste + 198 feature stilometriche) su 5 fold canonici",
    "e2_stylo_pos": "Evolutiva 2 — Stilometria evoluta (POS/tokenizzazione) + Specialisti tabellari + test clustering/Hungarian",
    "e3_encoders": "Evolutiva 3 — Encoder Bidirezionali (DeBERTa-v3-large, ModernBERT-large) con AWP & LLRD [GPU]",
    "e4_observers": "Evolutiva 4 — Observer LLMs (Fast-DetectGPT, Binoculars, Sniffer) -> CatBoost/LGBM [GPU -> CPU]",
    "e5_decoders": "Evolutiva 5 — Decoder LLMs 7B-14B (QLoRA + LLM2Vec + Hard-Negative SupCon) [GPU]",
    "e6_stacking": "Evolutiva 6 — Specialisti Intra-Famiglia + Meta-Stacking calibrato + Post-Processing finale",
}


def run_stages(
    stages: list[str],
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    env: ProjectEnv,
    active_folds: Optional[Iterable[int]] = None,
    save_models: bool = True,
) -> dict[str, Any]:
    """Esegue in sequenza gli stage abilitati della roadmap evolutiva."""
    stage_results: dict[str, Any] = {}
    for stage in stages:
        if stage == "e1_baseline":
            stage_results[stage] = run_e1_baseline(
                train_df=train_df,
                folds_df=folds_df,
                splits=splits,
                classes=classes,
                env=env,
                active_folds=active_folds,
                save_models=save_models,
            )
        elif stage in EVOLUTIVE_ROADMAP:
            raise NotImplementedError(
                f"Lo stage '{stage}' ({EVOLUTIVE_ROADMAP[stage]}) non è ancora implementato. "
                "Verrà aggiunto nella rispettiva evolutiva incrementale."
            )
        else:
            raise ValueError(
                f"Stage sconosciuto: '{stage}'. Disponibili: {list(EVOLUTIVE_ROADMAP.keys())}"
            )
    return stage_results


def run_level2_stacking(
    folds_df: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    classes: list[str],
    env: ProjectEnv,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Carica tutte le OOF disponibili, calibra, fitta lo stacker in Nested CV ed esporta la config."""
    all_oofs = load_all_oofs(env, include_ensembles=False)
    if not all_oofs:
        raise RuntimeError("Nessun file OOF trovato in artifacts/oof/. Esegui prima almeno uno stage.")

    y_true = folds_df["target"].to_numpy(dtype=np.int64)
    oof_arrays = {name: arr for name, (arr, _) in all_oofs.items()}
    stage_map = {name: meta.get("stage", "unknown") for name, (_, meta) in all_oofs.items()}

    config, ensemble_oof, ensemble_metrics = fit_calibrated_ensemble(
        oof_dict=oof_arrays,
        y_true=y_true,
        splits=splits,
        classes=classes,
        model_stages=stage_map,
    )

    save_oof_prediction(
        model_name="ensemble_current",
        probs=ensemble_oof,
        y_true=y_true,
        classes=classes,
        env=env,
        stage="stacking_level2",
        extra_meta={"strategy": config["selected_strategy"], "weights": config["weights"]},
    )

    config_path = env.artifacts_dir / "ensemble_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    entries = [meta for _, (_, meta) in all_oofs.items()] + [ensemble_metrics]
    update_experiments_log(entries, env)

    rows = []
    for e in entries:
        rows.append(
            {
                "name": e["name"],
                "stage": e.get("stage", "-"),
                "balanced_accuracy": round(float(e["balanced_accuracy"]), 5),
                "log_loss": round(float(e["log_loss"]), 5),
                "family_accuracy": round(float(e["family_accuracy"]), 5),
                "within_family_accuracy": round(float(e.get("within_family_accuracy", 0.0)), 5),
                "ece": round(float(e["ece"]), 5),
            }
        )
    leaderboard_df = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False).reset_index(drop=True)
    return config, leaderboard_df
