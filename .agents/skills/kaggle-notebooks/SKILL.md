---
name: kaggle-notebooks
description: >-
  Checklist e procedure per modificare, sincronizzare e validare i due notebook
  self-contained `notebooks/01 - training.ipynb` e `notebooks/02 - execution.ipynb`
  pronti per copia cella-per-cella su Kaggle. Attivare ogni volta che si aggiungono
  modelli, feature, stage evolutivi o modifiche alla pipeline di training/submission.
---

# Kaggle Self-Contained Notebooks Workflow

Usa questa guida ogni volta che modifichi la pipeline nei notebook self-contained (`00 - dataset.ipynb`, `01 - training.ipynb`, `02 - execution.ipynb`).

## Principi di Sincronizzazione
1. **Nessuna dipendenza da `src/`:** verifica sempre che nei notebook non compaiano `sys.path.insert(..., "src")` o import di moduli locali (`features`, `env`, `folds`, `evaluation`, `postprocess`, `stage_baseline`, `pipeline_runner`, `train_baseline`).
2. **Contratti condivisi tra `00 - dataset.ipynb`, `01 - training.ipynb` e `02 - execution.ipynb`:**
   - `00 - dataset.ipynb` esporta in `data/augmented/` (su Kaggle `/kaggle/working/augmented_dataset/`) i file `augmented_train.parquet`, `augmented_train_balanced.parquet`, `dataset_manifest.json`, `source_audit.csv` — **mai** un file chiamato `train.csv` per non collidere con il `train.csv` ufficiale.
   - La validazione CV e tutti gli array OOF di `01 - training.ipynb` restano **sempre `(2699, 18)` sulle sole righe ufficiali** (`train_regen*` eredita il fold di `source_prompt_id` senza mai entrare nel fold di validazione corrispondente).
   - Ogni nuovo modello/stage aggiunto in `01 - training.ipynb` deve salvare:
     - OOF `(2699, 18)` + metriche JSON in `artifacts/oof/<model_name>.{npy,json}` (con `dataset_sig`);
     - Pesi/artefatti in `artifacts/models/...`;
     - Configurazione aggiornata in `artifacts/ensemble_config.json` e `artifacts/experiments.json`.
   - Contestualmente, in `02 - execution.ipynb` va aggiunto l'handler di inferenza corrispondente per il prefisso del nuovo stage (es. `e2_*`, `e3_*`, `e4_*`, `e5_*`) e aggiornata la tabella dello **Stack Utilizzato**.
3. **Configurazione GPU/CUDA:**
   - Mantieni l'inizializzazione esplicita di `DEVICE` (`cuda` se disponibile), `N_GPUS`, `AMP_DTYPE` e il cleanup memoria (`gc.collect()`, `torch.cuda.empty_cache()`) tra fold/modelli.
   - Su Kaggle Dataset Notebook (`00 - dataset`): CPU + Internet ON (se usa `kagglehub`) oppure input montati -> *Save & Run All (Commit)* per esportare `/kaggle/working/augmented_dataset/`.
   - Su Kaggle Training Notebook (`01 - training`): collega l'output di `00 - dataset` + Internet ON + GPU (`T4 x2` / `P100`) -> *Save & Run All (Commit)* per esportare `/kaggle/working/artifacts/`.
   - Su Kaggle Execution Notebook (`02 - execution`): monta l'output di `01 - training` come Input Dataset + Internet OFF + GPU se presenti rami neurali in inferenza.

## Checklist di Verifica Locale
Dopo ogni modifica ai notebook:
1. Verifica che i JSON dei due notebook siano validi, privi di import locali esterni e sintatticamente validi.
2. Esegui `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
