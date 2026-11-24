"""Configurazione dei percorsi del progetto locale e rilevamento hardware."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ProjectEnv:
    """Contenitore immutabile dei percorsi operativi locali."""

    project_root: Path
    src_dir: Path
    data_dir: Path
    artifacts_dir: Path
    outputs_dir: Path
    submission_path: Path

    def resolve_artifact(self, relative_path: str) -> Optional[Path]:
        """Cerca un artefatto nella directory locale `artifacts/`."""
        candidate = self.artifacts_dir / relative_path
        if candidate.exists():
            return candidate
        return None

    def ensure_dirs(self) -> None:
        """Crea le directory di output locali necessarie."""
        for sub in ("oof", "models", "features"):
            (self.artifacts_dir / sub).mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)


def _find_local_root(start: Optional[Path] = None) -> Path:
    """Risale dalle directory correnti fino a trovare la root con `src/` e `data/`."""
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "src").is_dir() and (candidate / "data").is_dir():
            return candidate
    if (cur / "src").is_dir():
        return cur
    return cur


def detect_env(start: Optional[Path] = None) -> ProjectEnv:
    """Configura automaticamente i percorsi operativi del workspace locale."""
    root = _find_local_root(start)
    env = ProjectEnv(
        project_root=root,
        src_dir=root / "src",
        data_dir=root / "data",
        artifacts_dir=root / "artifacts",
        outputs_dir=root / "outputs",
        submission_path=root / "outputs" / "submission.parquet",
    )
    if str(env.src_dir) not in sys.path:
        sys.path.insert(0, str(env.src_dir))
    env.ensure_dirs()
    return env


def get_hardware_info() -> dict:
    """Restituisce un riepilogo leggero di CPU, RAM e GPU disponibili."""
    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "gpus": [],
    }
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / (1024**3), 1)
    except Exception:
        pass

    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpus"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 1),
                }
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        info["cuda_available"] = False
    return info
