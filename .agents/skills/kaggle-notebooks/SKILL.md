---
name: kaggle-notebooks
description: >-
  Checklist e procedure per modificare, sincronizzare e validare i due notebook
  self-contained `notebooks/01 - training.ipynb` e `notebooks/02 - execution.ipynb`
  pronti per copia cella-per-cella su Kaggle. Attivare ogni volta che si aggiungono
  modelli, feature, stage evolutivi o modifiche alla pipeline di training/submission.
---

# Kaggle Self-Contained Notebooks Workflow

Usa questa guida ogni volta che modifichi la pipeline nei due notebook principali.

## Principi di Sincronizzazione
1. **Nessuna dipendenza da `src/`:** verifica sempre che nei notebook non compaiano `sys.path.insert(..., "src")` o import di moduli locali (`features`, `env`, `folds`, `evaluation`, `postprocess`, `stage_baseline`, `pipeline_runner`, `train_baseline`).
2. **Contratti condivisi tra `01 - training.ipynb` e `02 - execution.ipynb`:**
   - Ogni nuovo modello/stage aggiunto in `01 - training.ipynb` deve salvare:
     - OOF `(2699, 18)` + metriche JSON in `artifacts/oof/<model_name>.{npy,json}`;
     - Pesi/artefatti in `artifacts/models/...`;
     - Configurazione aggiornata in `artifacts/ensemble_config.json` e `artifacts/experiments.json`.
   - Contestualmente, in `02 - execution.ipynb` va aggiunto l'handler di inferenza corrispondente per il prefisso del nuovo stage (es. `e2_*`, `e3_*`, `e4_*`, `e5_*`) e aggiornata la tabella dello **Stack Utilizzato**.
3. **Configurazione GPU/CUDA:**
   - Mantieni l'inizializzazione esplicita di `DEVICE` (`cuda` se disponibile), `N_GPUS`, `AMP_DTYPE` e il cleanup memoria (`gc.collect()`, `torch.cuda.empty_cache()`) tra fold/modelli.
   - Su Kaggle Training Notebook: Internet ON + GPU (`T4 x2` / `P100`) + *Save & Run All (Commit)* per esportare `/kaggle/working/artifacts/`.
   - Su Kaggle Execution Notebook: monta l'output di `01 - training` come Input Dataset + Internet OFF + GPU se presenti rami neurali in inferenza.

## Checklist di Verifica Locale
Dopo ogni modifica ai notebook:
1. Verifica che i JSON dei due notebook siano validi, privi di import locali esterni e sintatticamente validi.
2. Esegui `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
