"""Test automatici della pipeline canonica (fold, metriche, calibrazione, submission)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from env import detect_env
from evaluation import compute_ece, evaluate_oof
from folds import N_SPLITS, load_or_create_folds
from postprocess import (
    apply_ensemble_config,
    fit_calibrated_ensemble,
    fit_temperature_scaling,
    soft_sinkhorn,
    temperature_scale_probs,
    validate_and_save_submission,
)


class TestPipelineCore(unittest.TestCase):
    """Suite veloce per verificare integrità dei fold, metriche e guardrail di inferenza."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.env = detect_env(ROOT)
        cls.train_df = pd.read_csv(cls.env.data_dir / "train.csv")
        cls.test_df = pd.read_csv(cls.env.data_dir / "test.csv")

    def test_canonical_folds_zero_leakage(self) -> None:
        folds_df, splits, classes = load_or_create_folds(self.train_df, env=None, force_recreate=True)
        self.assertEqual(len(classes), 18)
        self.assertEqual(len(splits), N_SPLITS)
        self.assertEqual(len(folds_df), len(self.train_df))
        # Nessun prompt_id deve comparire in più di un fold
        self.assertEqual(int(folds_df.groupby("prompt_id")["fold"].nunique().max()), 1)
        seen_val = np.concatenate([va for _, va in splits])
        self.assertEqual(len(seen_val), len(self.train_df))
        self.assertEqual(len(np.unique(seen_val)), len(self.train_df))

    def test_evaluation_and_ece_bounds(self) -> None:
        classes = sorted(self.train_df["model"].unique().tolist())
        rng = np.random.default_rng(7)
        y = np.arange(180) % 18
        probs = rng.dirichlet(np.ones(18), size=180)
        res = evaluate_oof(y, probs, classes, name="rand")
        self.assertGreaterEqual(res["balanced_accuracy"], 0.0)
        self.assertLessEqual(res["balanced_accuracy"], 1.0)
        self.assertGreater(res["log_loss"], 0.0)
        ece = compute_ece(y, probs)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_temperature_and_ensemble_with_small_test_guardrail(self) -> None:
        folds_df, splits, classes = load_or_create_folds(self.train_df, env=None, force_recreate=True)
        y = folds_df["target"].to_numpy()
        n, k = len(y), len(classes)

        # Costruisce OOF sintetici leggermente informativi ma overconfident
        rng = np.random.default_rng(42)
        logits_a = rng.normal(0.0, 1.0, size=(n, k))
        logits_a[np.arange(n), y] += 2.2
        logits_b = rng.normal(0.0, 1.0, size=(n, k))
        logits_b[np.arange(n), y] += 1.6
        p_a = np.exp(logits_a * 2.5)
        p_a /= p_a.sum(axis=1, keepdims=True)
        p_b = np.exp(logits_b * 1.5)
        p_b /= p_b.sum(axis=1, keepdims=True)

        t_opt, ll_cal = fit_temperature_scaling(p_a, y)
        self.assertGreater(t_opt, 1.0)
        self.assertGreater(ll_cal, 0.0)

        cfg, ens_oof, ens_metrics = fit_calibrated_ensemble(
            {"m_a": p_a, "m_b": p_b}, y, splits, classes, {"m_a": "e1", "m_b": "e2"}
        )
        self.assertGreater(ens_metrics["balanced_accuracy"], 0.5)
        self.assertEqual(ens_oof.shape, (n, k))

        # Test guardrail su test_df locale (N=3 < 36): Sinkhorn non deve alterare o crashare
        small_probs = np.array([[0.7] + [0.3 / 17] * 17] * len(self.test_df))
        sink_out = soft_sinkhorn(small_probs)
        np.testing.assert_allclose(sink_out, small_probs / small_probs.sum(axis=1, keepdims=True))

        test_dict = {m: small_probs for m in cfg["models"]}
        pred_idx, blended = apply_ensemble_config(test_dict, cfg)
        self.assertEqual(len(pred_idx), len(self.test_df))
        self.assertEqual(blended.shape, (len(self.test_df), k))

        with tempfile.TemporaryDirectory() as tmp:
            out_pq = Path(tmp) / "submission.parquet"
            sub = validate_and_save_submission(
                self.test_df,
                [classes[i] for i in pred_idx],
                set(classes),
                out_pq,
            )
            self.assertTrue(out_pq.exists())
            self.assertEqual(len(sub), len(self.test_df))
            self.assertEqual(list(sub.columns), ["id", "model"])

    def test_self_contained_notebooks_valid_and_no_external_src(self) -> None:
        forbidden = {
            "src", "env", "folds", "evaluation", "postprocess",
            "stage_baseline", "pipeline_runner", "features", "train_baseline", "eda",
        }
        for nb_name in ("01 - training.ipynb", "02 - execution.ipynb"):
            nb_path = ROOT / "notebooks" / nb_name
            self.assertTrue(nb_path.exists(), f"Missing {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(nb["cells"]), 7)
            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                src = "".join(cell.get("source", []))
                tree = ast.parse(src, filename=f"{nb_name}#cell{idx}")
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertNotIn(top, forbidden, f"Forbidden import {top} in {nb_name}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        top = node.module.split(".")[0]
                        self.assertNotIn(top, forbidden, f"Forbidden from-import {top} in {nb_name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
