# Name That LLM — Kaggle Competition

Workspace locale per analisi esplorativa, feature engineering stilometrico, validazione 5-fold e sviluppo dei modelli per la competizione Kaggle [**Name That LLM**](https://www.kaggle.com/competitions/name-the-llm/overview).

## Stato attuale del progetto
- **Task:** classificazione multi-classe su **18 modelli LLM** a partire da un singolo paragrafo di testo (`text`).
- **Metrica di valutazione:** **Balanced Accuracy** (media del recall sulle 18 classi), affiancata da **Multi-Class Log-Loss**, **Family Accuracy / Within-Family Accuracy** ed **ECE**.
- **Dataset locale (`data/`):**
  - `train.csv`: 2.699 testi con colonne `id`, `prompt_id`, `text`, `model` (150 prompt unici, 18 modelli per prompt tranne `p002` con 17 modelli).
  - `test.csv`: 3 testi segnaposto con colonne `id`, `text`.
  - `sample_submission.parquet`: schema di esempio (`id`, `model`).
- **Protocollo CV unificato (`artifacts/folds.csv`):** 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` raggruppato per `prompt_id` (zero *topic leakage*).
- **Workflow a 3 Notebook Self-Contained (pronti da copiare cella per cella su Kaggle):**
  1. `notebooks/00 - dataset.ipynb` — Costruzione e pulizia anti-leakage del dataset aumentato (`augmented_train.parquet`, `augmented_train_balanced.parquet`, `dataset_manifest.json`, `source_audit.csv`).
  2. `notebooks/01 - training.ipynb` — Training (su dataset aumentato o solo ufficiale, con validazione OOF rigorosa sulle 2.699 righe ufficiali), 5-fold CV, GPU/CUDA setup, Stacking Livello 2 ed esportazione artefatti in `artifacts/`.
  3. `notebooks/02 - execution.ipynb` — Richiamo dei modelli addestrati (o modalità `New Baseline` inline), visualizzazione dello stack utilizzato e costruzione/validazione di `submission.parquet`.
- **Piano Evolutivo:** descritto in [Evolutive.md](Evolutive.md), organizzato in step incrementali (`E1` -> `E6`) sullo stesso protocollo di validazione.
- **Istruzioni Antigravity:** definite in [AGENTS.md](AGENTS.md) e `.agents/skills/kaggle-notebooks/SKILL.md`.

---

## Struttura della repository
```text
name-the-llm/
├── artifacts/                       # Stato CV, OOF e bundle modelli locali
│   ├── folds.csv                    # 5 fold canonici StratifiedGroupKFold(prompt_id)
│   ├── classes.json                 # Lista ordinata dei 18 modelli target
│   ├── ensemble_config.json         # Modelli attivi, temperature, pesi e post-processing
│   ├── experiments.json             # Registro storico delle metriche CV
│   ├── oof/                         # Predizioni OOF (2699 x 18) .npy + .json
│   └── models/                      # Pesi / bundle salvati in locale
├── data/                            # Dataset della competizione (esclusi da git)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.parquet
├── notebooks/
│   ├── 00 - dataset.ipynb           # Costruzione dataset aumentato anti-leakage (self-contained)
│   ├── 01 - training.ipynb          # Notebook principale di Training (self-contained, GPU/CUDA)
│   ├── 02 - execution.ipynb         # Notebook di Execution, Stack & Submission (self-contained)
│   ├── baseline.ipynb               # Notebook starter originale
│   └── new_baseline_self.ipynb      # Notebook esplorativo baseline locale
├── .agents/                         # Skill Antigravity per il workflow a 2 notebook
├── AGENTS.md                        # Regole Antigravity del repository
├── src/
│   ├── env.py                       # Percorsi del workspace locale e info hardware
│   ├── folds.py                     # Generazione e validazione anti-leakage dei fold canonici
│   ├── evaluation.py                # Metriche canoniche (BA, Log-Loss, Family Acc, ECE)
│   ├── postprocess.py               # Temperature scaling, blend Nested CV, Sinkhorn, validazione
│   ├── stage_baseline.py            # Evolutiva 1 (TF-IDF 4 viste + 198 feature stilometriche)
│   ├── pipeline_runner.py           # Dispatcher delle evolutive e Stacking Livello 2
│   ├── eda.py                       # Analisi esplorativa
│   ├── features.py                  # Estrazione delle 198 feature stilometriche
│   └── train_baseline.py            # Benchmark 5-fold GroupKFold e error analysis
├── tests/
│   └── test_pipeline.py             # Test automatici su fold, metriche, calibrazione e submission
├── Evolutive.md                     # Piano teorico e strategico completo
├── Teoria.md                        # Spiegazione matematica della baseline
└── requirements.txt
```

---

## Configurazione ambiente locale
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Se i file in `data/` non sono ancora presenti)* scaricare ed estrarre il dataset via Kaggle CLI:
```powershell
kaggle competitions download -c name-that-llm -p data
Expand-Archive -Path data\name-that-llm.zip -DestinationPath data -Force
Remove-Item data\name-the-llm.zip
```

Per verificare l'integrità della pipeline:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
