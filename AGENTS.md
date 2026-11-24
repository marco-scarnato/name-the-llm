# AGENTS.md — Name That LLM

Istruzioni operative permanenti per Antigravity in questa repository.

## 1. Regola Principale: Workflow a 2 Notebook Self-Contained

D'ora in poi **tutto lo sviluppo attivo** deve avvenire esclusivamente dentro questi due notebook:
1. `notebooks/01 - training.ipynb` — Tutto ciò che serve per addestramento, validazione 5-fold, calcolo OOF, calibrazione/stacking di Livello 2 ed esportazione di modelli e artefatti.
2. `notebooks/02 - execution.ipynb` — Richiamo dei modelli addestrati (con fallback/modalità New Baseline integrata), visualizzazione dello stack utilizzato, classificazione su `test.csv` e generazione/validazione di `submission.parquet`.

### Regole ferree per entrambi i notebook
- **ZERO import da file Python esterni del progetto:** non importare mai `src/...` né creare nuovi `.py` esterni da richiamare nei notebook. Tutto il codice (feature engineering, metriche, modelli, stacking, inferenza, post-processing) deve essere **100% autocontenuto nelle celle** affinché ogni cella possa essere copiata direttamente una per una su Kaggle.
- **GPU / CUDA attiva di default:** l'ambiente locale è configurato con PyTorch CUDA `12.8` (`NVIDIA GeForce GTX 1650`, 4 GB VRAM) e su Kaggle si usano GPU `T4 x2` / `P100`. Impostare sempre `DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")`, `cudnn.benchmark = True` e AMP (`bf16`/`fp16`) dove applicabile per i rami neurali. Tenere presente che:
  - Locally la VRAM è 4 GB (usare batch piccoli/modelli leggeri in locale e GPU Kaggle per encoder/decoder grandi).
  - La build pip standard di `lightgbm` non ha il supporto GPU compilato (`-DUSE_GPU=1`), quindi `LGBMClassifier` va eseguito su CPU (`n_jobs=-1`).
- **Auto-rilevamento Locale vs Kaggle:**
  - `data/`: localmente `data/`, su Kaggle `/kaggle/input/competitions/name-that-llm` o `/kaggle/input/name-that-llm`.
  - Output di `01 - training.ipynb`: localmente `artifacts/`, su Kaggle `/kaggle/working/artifacts/`.
  - Input di `02 - execution.ipynb`: localmente `artifacts/`, su Kaggle ricerca automatica dentro `/kaggle/input/` del dataset o output del notebook di training contenente `ensemble_config.json` / `models/`.
  - Output finale di `02 - execution.ipynb`: localmente `outputs/submission.parquet`, su Kaggle `/kaggle/working/submission.parquet`.
- **Nessuno scaffolding CLI kernel:** non reintrodurre `kaggle_kernels/`, `kaggle_runner.py` o configurazioni di push remoto. I notebook vengono copiati manualmente cella per cella su Kaggle.

## 2. Protocollo Tecnico della Competizione
- **Task:** classificazione multi-classe su **18 modelli LLM** a partire da `text` (Balanced Accuracy).
- **Zero Topic Leakage:** `prompt_id` non esiste in `test.csv` e non va mai passato come feature; si usa solo per raggruppare la CV canonica (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`).
- **Guardrail `submission.parquet`:** colonne esatte `["id", "model"]`, lunghezza e ordine allineati a `test.csv`, zero NaN, sole 18 etichette valide. Soft Sinkhorn va applicato solo quando `N_test >= max(36, 2 * n_classes)` (mai sul `test.csv` segnaposto locale da 3 righe).

## 3. Ambiente e Verifiche
- Interprete di progetto: `.\.venv\Scripts\python.exe` (kernel Jupyter `python3`, Python 3.12 + PyTorch CUDA `12.8`).
- Documentazione di riferimento: [Evolutive.md](Evolutive.md), [Teoria.md](Teoria.md), [README.md](README.md).
- Test automatici di integrità: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
