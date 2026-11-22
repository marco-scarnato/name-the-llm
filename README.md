# Name That LLM — Kaggle Competition

Workspace locale per analisi esplorativa, feature engineering stilometrico e benchmark di classificazione sulla competizione Kaggle [**Name That LLM**](https://www.kaggle.com/competitions/name-the-llm/overview).

## Stato attuale del progetto
- **Task:** classificazione multi-classe su **18 modelli LLM** a partire da un singolo paragrafo di testo.
- **Metrica di valutazione:** **Balanced Accuracy** (media del recall sulle 18 classi).
- **Dataset locale (`data/`):**
  - `train.csv`: 2.699 testi con colonne `id`, `prompt_id`, `text`, `model` (150 prompt unici, 18 modelli per prompt tranne `p002` con 17 modelli).
  - `test.csv`: 3 testi segnaposto con colonne `id`, `text`.
  - `sample_submission.parquet`: schema di esempio (`id`, `model`).
- **Feature usate dai modelli:** estratte **esclusivamente dalla colonna `text`**. `prompt_id` non è una feature (non esiste in `test.csv`) e non viene mai passato in input ai classificatori.
- **Strategia di validazione:** `GroupKFold(n_splits=5)` usa `prompt_id` **solo per raggruppare gli split di cross-validation**, così tutte le 18 risposte allo stesso prompt restano insieme in train o in validation e la valutazione avviene sempre su prompt mai visti (come nel test set).

---

## Struttura della repository
```text
name-the-llm/
├── data/                         # File scaricati da Kaggle (esclusi da git)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.parquet
├── src/
│   ├── eda.py                    # Analisi esplorativa e impronte stilometriche
│   ├── features.py               # Modulo di estrazione delle 198 feature stilometriche
│   └── train_baseline.py         # Benchmark 5-fold GroupKFold e error analysis
├── outputs/                      # Risultati e grafici generati dagli script (esclusi da git)
│   ├── eda/
│   │   ├── stylometry_heatmap.png
│   │   └── summary.json
│   └── baseline/
│       ├── confusion_matrix.png
│       └── cv_results.json
├── .gitignore
├── requirements.txt              # Dipendenze Python con versioni fissate
└── README.md
```

---

## Configurazione dell'ambiente
Tutti gli script vanno eseguiti dalla **root del progetto** (`name-the-llm/`) utilizzando il virtual environment `.venv`.

1. Attivare il virtual environment (PowerShell):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Installare o allineare le dipendenze alle versioni fissate:
   ```powershell
   pip install -r requirements.txt
   ```
3. *(Se i file in `data/` non sono ancora presenti)* scaricare ed estrarre il dataset via Kaggle CLI:
   ```powershell
   kaggle competitions download -c name-the-llm -p data
   Expand-Archive -Path data\name-the-llm.zip -DestinationPath data -Force
   Remove-Item data\name-the-llm.zip
   ```

---

## Guida dettagliata agli script

### 1. `src/eda.py` — Analisi esplorativa (EDA)
Esegue il controllo qualità sul dataset, verifica la separazione lessicale tra `train.csv` e `test.csv` e calcola le medie stilometriche per ciascuno dei 18 modelli.

**Esecuzione:**
```powershell
python src/eda.py
```

**Cosa fa nello specifico:**
- Stampa dimensioni, colonne, conteggio nulli, unicità dei testi, numero di `prompt_id` e controlli su eventuali prompt incompleti o coppie `(prompt_id, model)` duplicate.
- Calcola la similarità coseno TF-IDF massima tra ogni riga di `test.csv` e tutti i testi di `train.csv`.
- Richiama `extract_quick_signals(df)` per estrarre 23 statistiche descrittive rapide (lunghezza caratteri/parole/frasi, TTR, `—` con/senza spazi, `–`, `:`, `;`, virgole ogni 100 parole, parentesi, virgolette curve/dritte, contrazioni, caratteri non-ASCII, ecc.) e stampa la tabella delle medie per modello.

**Output generati in `outputs/eda/`:**
- `stylometry_heatmap.png`: heatmap degli z-score delle medie stilometriche per ciascuno dei 18 modelli.
- `summary.json`: riepilogo strutturato con forme dei file, lista dei modelli, prompt incompleti, similarità train/test e medie per modello.

---

### 2. `src/features.py` — Estrazione feature stilometriche
Modulo riutilizzabile che definisce `extract_stylometric_features(texts)` per trasformare una sequenza di testi in **198 feature numeriche** indipendenti dal topic del prompt.

**Categorie di feature estratte:**
- **Lunghezza e ritmo delle frasi (15):** `char_len`, `log_char_len`, `word_count`, `sent_count`, media/deviazione standard/coefficiente di variazione/min/max/range delle parole per frase, lunghezza di prima e ultima frase e relativi rapporti con la media.
- **Morfologia delle parole (6):** lunghezza media/deviazione standard delle parole alfabetiche e proporzione di parole corte (`<=3`), medie (`4-6`), lunghe (`>=7`) e molto lunghe (`>=10`).
- **Ricchezza lessicale (4):** `ttr`, `root_ttr`, `hapax_ratio` ed entropia di Shannon sui caratteri (`char_entropy` via `_char_entropy`).
- **Maiuscole, cifre, non-ASCII e contrazioni (9):** rapporti su caratteri e parole, conteggio/tasso non-ASCII e contrazioni.
- **Punteggiatura e tipografia (34):** conteggi, tassi ogni 100 parole / per frase e flag binari per `—` (totale, con spazi, senza spazi), `–`, `-`, `--`, `:`, `;`, `,`, `.`, `?`, `!`, puntini di sospensione, `(`, virgolette curve (`“”‘’`), virgolette dritte (`"'`) e tasso di frasi aperte da congiunzioni.
- **Pattern retorici e discorsivi (22):** densità ogni 100 parole di pattern regex (`not just/only/merely`, `rather than`, connettivi di contrasto/additivi/causali, hedging, enfasi, parole in `-ing`, avverbi in `-ly`, sostantivi in `-tion/-ment/...`, ecc.).
- **Aperture di frase (20):** frequenza per frase delle 20 parole iniziali più comuni (`sstart_*`).
- **Function words (88):** frequenza ogni 100 parole alfabetiche di 88 parole funzionali inglesi (`fw_*`).

**Uso da Python (dalla root del progetto):**
```python
import sys
sys.path.insert(0, "src")

import pandas as pd
from features import extract_stylometric_features

df = pd.read_csv("data/train.csv")
X_stylo = extract_stylometric_features(df["text"])
print(X_stylo.shape)  # (2699, 198)
```

---

### 3. `src/train_baseline.py` — Benchmark 5-fold GroupKFold ed error analysis
Addestra e valuta in cross-validation (5 fold raggruppati per `prompt_id`) una baseline multi-vista che combina TF-IDF e le 198 feature stilometriche. Tutti i modelli ricevono in input **solo il testo (`text`)**; `prompt_id` viene utilizzato unicamente per separare i fold di train e validation ed evitare leakage sull'argomento dei prompt.

**Esecuzione:**
```powershell
python -u src/train_baseline.py
```
*(Il flag `-u` mostra l'avanzamento di ogni fold in tempo reale senza buffering dell'output).*

**Cosa fa nello specifico:**
1. Estrae le 198 feature stilometriche tramite `extract_stylometric_features`.
2. Per ciascuno dei 5 fold di `GroupKFold(n_splits=5)` (verificando che i `prompt_id` di train e validation siano disgiunti):
   - Adatta sul solo training set (`fit_transform_views`) 4 viste TF-IDF definite in `build_tfidf_views()`:
     - `word_lower`: n-grammi di parole `(1, 3)` minuscoli (`max_features=80000`, peso `1.0`).
     - `word_punct_cased`: n-grammi `(1, 3)` di parole + punteggiatura case-sensitive (`max_features=100000`, peso `1.15`).
     - `char_cased`: n-grammi di caratteri `(2, 5)` case-sensitive (`max_features=150000`, peso `1.25`).
     - `char_wb`: n-grammi di caratteri intra-parola `(3, 5)` minuscoli (`max_features=80000`, peso `0.9`).
   - Standardizza con `StandardScaler` e applica clipping `[-6, 6]` alle feature stilometriche, scalando il blocco denso (`0.08`) prima della concatenazione con il blocco TF-IDF.
   - Addestra 5 classificatori:
     - `tfidf_stylo_logreg`: `LogisticRegression` (`C=6.0`, `solver="lbfgs"`) su TF-IDF + stilometria.
     - `tfidf_stylo_lsvc`: `LinearSVC` (`C=0.6`) su TF-IDF + stilometria con probabilità stimate via `temperature_softmax(..., temp=0.35)`.
     - `tfidf_stylo_ridge`: Ridge Classification in forma duale esatta (`fit_predict_dual_ridge`, `alpha=1.5`) convertita in probabilità con `temperature_softmax(..., temp=0.18)`.
     - `tfidf_cnb`: `ComplementNB` (`alpha=0.15`) sul solo blocco TF-IDF.
     - `stylo_lgbm`: `LGBMClassifier` sulle sole 198 feature stilometriche.
3. Calcola la **Balanced Accuracy OOF** dei 5 modelli singoli e di 3 combinazioni lineari pesate (`blend_linear_only`, `blend_linear_lgbm`, `blend_all_diverse`).
4. Seleziona il blend migliore tra i candidati valutati ed esegue l'error analysis: accuracy esatta, accuracy per famiglia (`get_family`), quota di errori tra modelli della stessa famiglia, recall per classe e top 20 coppie di confusione.

**Output generati in `outputs/baseline/`:**
- `cv_results.json`: punteggi CV di modelli e blend, modello migliore, recall per classe, statistiche per famiglia e top 20 coppie di confusione.
- `confusion_matrix.png`: matrice di confusione OOF 18x18 del miglior blend valutato.
