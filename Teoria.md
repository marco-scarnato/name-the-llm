# Teoria della Baseline — *Name That LLM*

Questo documento spiega le basi teoriche della pipeline implementata in `src/` e ricostruita passo dopo passo in `notebooks/new_baseline_self.ipynb`, collegando ogni concetto matematico alla sua applicazione pratica nel codice.

---

## 1. Natura del problema: Authorship Attribution su LLM

In una classica classificazione di testi (es. *news categorization* o *sentiment analysis*), il modello cerca **parole di contenuto** (nomi, verbi tematici, concetti). Nel nostro caso questo approccio fallisce.

In `data/train.csv`:
- Esistono **150 `prompt_id` unici**;
- Per ogni prompt sono presenti le risposte di **18 LLM diversi** (tranne `p002` con 17);
- Tutti i testi sono **singoli paragrafi** (0% di newline).

Di conseguenza, le parole legate all'argomento (es. *"atomi"*, *"linguaggio"*, *"storia"*) compaiono in tutti e 18 i modelli per lo stesso prompt: rappresentano il **topic del prompt**, non l'identità dell'autore.

Ciò che distingue un LLM da un altro è invece l'**impronta stilometrica e di tokenizzazione**:
- preferenze tipografiche (es. *em-dash* `—` con spazi o senza spazi, virgolette curve `“”‘’` vs dritte `"'`);
- densità di punteggiatura (`:`, `;`, `,`, parentesi);
- ritmo sintattico (lunghezza media e varianza delle frasi);
- distribuzione di *function words* (articoli, preposizioni, connettivi) e pattern retorici ricorrenti (*"not just ... but ..."*, *"rather than"*, ecc.).

![Segnale Stilometrico Reale sul Training Set](docs/images/stylometry_families.png)

Dal grafico reale estratto su `train.csv` emergono già separazioni nette tra famiglie:
1. **Em-Dash (`—`):** i modelli `gemini-*` e `qwen3.8-max` non lo usano quasi mai (~0), `claude-*` e `glm-*` ne fanno uso intensivo, e persino dentro Anthropic `claude-opus-4-6` e `claude-opus-5` usano la forma spaziata (` — `) mentre `claude-fable-5`, `claude-opus-4-8` e `claude-sonnet-5` usano quasi solo la forma non spaziata.
2. **Virgolette:** `claude-*` e `glm-*` usano esclusivamente virgolette dritte (`"` e `'`), mentre la famiglia `gpt-*` usa quasi esclusivamente virgolette curve (`“`, `”`, `’`).
3. **Spazio punteggiatura (`:` vs `,`):** `gemini-*` si colloca in basso a sinistra (pochi due punti e poche virgole), `qwen3.8-max` ha la densità massima di virgole, `gpt-5.x` sta in alto a destra.

---

## 2. Validazione senza Data Leakage (`GroupKFold` / `StratifiedGroupKFold`)

Perché usiamo `prompt_id` **solo** per dividere i dati e **mai** come feature?
1. `test.csv` contiene solo `id` e `text`: `prompt_id` non esiste al momento della predizione.
2. Le righe di `test.csv` appartengono a prompt mai visti in `train.csv` (similarità coseno TF-IDF massima `0.123–0.149` verificata da `src/eda.py`).

Se usassimo uno split casuale (`KFold` o `StratifiedKFold`), risposte allo stesso prompt finirebbero sia nel training set sia nel validation set, permettendo al modello di riconoscere l'argomento invece dello stile (*topic leakage*).

```mermaid
flowchart TD
    A["train.csv (2.699 testi, 150 prompt_id)"] --> B{"Tipo di Split"}
    B -->|"KFold casuale (ERRATO)"| C["Stesso prompt_id in Train e Valid -> Topic Leakage (CV gonfiata)"]
    B -->|"StratifiedGroupKFold / GroupKFold su prompt_id"| D["Prompt disgiunti tra Train (80%) e Valid (20%)"]
    D --> E["Valutazione realistica su argomenti mai visti, come test.csv"]
```

In pratica:
- `src/train_baseline.py` usa `GroupKFold(n_splits=5)` su tutti i 150 prompt (5 fold completi Out-Of-Fold).
- `notebooks/new_baseline_self.ipynb` usa `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` per costruire subito `train_df` (120 prompt, 2.160 righe) e `valid_df` (30 prompt, 539 righe) con `prompt_id` completamente disgiunti.

---

## 3. Rappresentazione del testo: Multi-View TF-IDF + Stilometria

Un singolo vettore di parole non basta a catturare sia il lessico funzionale sia la punteggiatura e i sub-token. Per questo combiniamo **4 viste TF-IDF sparse** e **198 feature stilometriche dense**.

### 3.1 TF-IDF sublineare e normalizzazione $L_2$

Per ciascuna vista, ogni termine o n-gramma $t$ in un documento $d$ viene pesato con TF sublineare e IDF liscio:

$$\text{tf}_{\text{sub}}(t, d) = \begin{cases} 1 + \ln(\text{count}(t, d)) & \text{se } \text{count}(t, d) > 0 \\ 0 & \text{altrimenti} \end{cases}$$

$$\text{idf}(t) = \ln\left(\frac{1 + N_{\text{train}}}{1 + \text{df}(t)}\right) + 1$$

Il vettore risultante viene poi normalizzato a norma unitaria $L_2$ per rendere confrontabili testi di lunghezza diversa:

$$\tilde{x}_d = \frac{x_d}{\|x_d\|_2}$$

> **Regola anti-leakage:** `fit_transform` viene eseguito **solo** su `train_df` (o sul fold di training); su validation si applica solo `transform`, usando vocabolario e pesi $\text{idf}$ appresi dal training.

### 3.2 Perché 4 viste TF-IDF diverse (`build_tfidf_views`)

| Vista | Analizzatore | N-gram | Case | Peso | Cosa cattura dal punto di vista teorico |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `word_lower` | Parole (`\b\w+\b`) | 1–3 | No | `1.00` | Collocazioni lessicali e sequenze di function words (es. *"rather than a"*) |
| `word_punct_cased` | Parole + punteggiatura | 1–3 | Sì | `1.15` | Interazione tra maiuscole, parole e segni di interpunzione (es. `—`, `:`, virgolette) |
| `char_cased` | Caratteri continui | 2–5 | Sì | `1.25` | Prefissi/suffissi, spaziature tipografiche (`" — "`), maiuscole, caratteri Unicode |
| `char_wb` | Caratteri intra-parola | 3–5 | No | `0.90` | Morfologia pura delle parole ignorando gli spazi ai bordi |

Concatenando le 4 viste con `hstack`, ciascun testo è rappresentato da un vettore sparso di dimensione complessiva ~274k feature sul singolo split (fino a ~410k massime su tutti i vocabolari).

### 3.3 Le 198 feature stilometriche (`src/features.py`)

Oltre agli n-grammi, `extract_stylometric_features` estrae statistiche globali sull'intero paragrafo che un TF-IDF locale non può misurare direttamente:

- **Ritmo del periodo:** lunghezza media $\mu$, deviazione standard $\sigma$, coefficiente di variazione $\text{CV} = \sigma / \mu$, lunghezza di prima e ultima frase e rapporti con la media.
- **Ricchezza lessicale:**
  - Type-Token Ratio: $\text{TTR} = \frac{V}{N}$ e variante corretta per la lunghezza del testo $\text{Root-TTR} = \frac{V}{\sqrt{N}}$ (dove $V$ è il numero di parole uniche e $N$ il totale delle parole alfabetiche);
  - Rapporto *hapax legomena* (parole usate una sola volta);
  - **Entropia di Shannon sui caratteri** (`_char_entropy`):
    $$H(d) = -\sum_{c \in \Sigma} p(c)\,\log_2 p(c)$$
    che misura quanto è variegata la distribuzione dei caratteri nel testo.
- **Tipografia e punteggiatura:** conteggi assoluti e tassi ogni 100 parole / per frase di `—` (totale, con spazi, senza spazi), `–`, `-`, `:`, `;`, `,`, virgolette curve vs dritte, contrazioni e caratteri non-ASCII.
- **Pattern retorici e function words:** densità di 22 costrutti sintattico-retorici (`not just/only`, `rather than`, `it is`, gerundi `-ing`, avverbi `-ly`, ecc.), 20 parole di apertura frase e 88 *function words*.

### 3.4 Fusione Sparse + Dense (`StandardScaler` + `st_scale`)

Le 4 viste TF-IDF sono già normalizzate $L_2$ (ciascuna ha norma 1, quindi norma quadratica totale $\approx 1^2 + 1.15^2 + 1.25^2 + 0.9^2 \approx 4.7$).  
Al contrario, le 198 feature stilometriche hanno scale eterogenee (es. `char_len` ~750 vs `ttr` ~0.82). Per integrarle nei modelli lineari:
1. Applichiamo `StandardScaler` (fit **solo** su train): $z_j = \frac{x_j - \mu_j}{\sigma_j}$.
2. Applichiamo clipping `[-6, 6]` per limitare l'effetto di eventuali outlier estremi.
3. Moltiplichiamo il blocco denso per `st_scale = 0.08`: con 198 feature standardizzate ($E[\|z\|_2^2] \approx 198$), moltiplicare per $0.08$ porta la norma quadratica del blocco stilometrico a $0.08^2 \times 198 \approx 1.27$, rendendo il suo peso geometrico comparabile a una delle viste TF-IDF senza soffocarle.

---

## 4. Architettura della Baseline: i 5 Modelli e l'Ensemble

```mermaid
flowchart LR
    T["Testo grezzo (text)"] --> V1["4 Viste TF-IDF Sparse (~274k col)"]
    T --> V2["198 Feature Stilometriche Dense"]
    V2 --> S["StandardScaler + Clip[-6,6] * 0.08"]
    V1 --> H["hstack (Matrice Combinata)"]
    S --> H

    H --> M1["1. Logistic Regression (OvR L2)"]
    H --> M2["2. LinearSVC + Softmax(T=0.35)"]
    H --> M3["3. Dual Ridge (Kernel N x N) + Softmax(T=0.18)"]
    V1 --> M4["4. Complement Naive Bayes"]
    V2 --> M5["5. LightGBM (alberi su 198 feat. dense)"]

    M1 --> B["Media Pesata Probabilità (Blend)"]
    M2 --> B
    M3 --> B
    M4 --> B
    M5 --> B
    B --> P["argmax -> Predizione Modello (18 classi)"]
```

Usare 5 famiglie algoritmiche diverse riduce la varianza e sfrutta proprietà complementari:

1. **Logistic Regression (`C=6.0`, L2):** minimizza la *binary/multiclass cross-entropy* regolarizzata; restituisce probabilità naturalmente ben calibrate. Su matrici sparse ad alta dimensionalità in `notebooks/new_baseline_self.ipynb`, la variante `OneVsRestClassifier(..., solver="liblinear")` converge rapidamente in ~24s su un fold.
2. **LinearSVC (`C=0.6`):** minimizza la *hinge loss* massimizzando il margine geometrico tra le classi nello spazio ad alta dimensione. I suoi output sono distanze dall'iperpiano $z \in \mathbb{R}^{18}$, non probabilità; li convertiamo tramite **Temperature Softmax**:
   $$P(y = k \mid x) = \frac{\exp(z_k / T)}{\sum_{j=1}^{K} \exp(z_j / T)}$$
   Con $T = 0.35 < 1$, le differenze di margine vengono amplificate per allineare la sicurezza delle predizioni a quelle di una Logistic Regression.
3. **Exact Dual Ridge (`alpha=1.5`, `fit_predict_dual_ridge`):** risolve la regressione Ridge multiclasse $\min_W \|XW - Y\|_F^2 + \alpha \|W\|_F^2$. Poiché il numero di esempi ($N \approx 2.160$) è molto più piccolo del numero di feature ($D \approx 274.000$), anziché invertire una matrice $D \times D$ sfruttiamo l'identità duale (*kernel trick* lineare):
   $$W = X^\top (X X^\top + \alpha I_N)^{-1} Y \implies \hat{Y}_{\text{val}} = K_{\text{val}} (K_{\text{tr}} + \alpha I_N)^{-1} Y$$
   dove $K_{\text{tr}} = X_{\text{tr,tfidf}} X_{\text{tr,tfidf}}^\top + s^2 X_{\text{tr,st}} X_{\text{tr,st}}^\top$ è una matrice densa di soli $2.160 \times 2.160$, risolvibile in forma esatta in pochi secondi. Anche gli score Ridge vengono calibrati con `temperature_softmax(..., temp=0.18)`.
4. **Complement Naive Bayes (`ComplementNB`, `alpha=0.15`):** applicato **solo** al blocco TF-IDF perché richiede feature non negative. Stima i pesi di ciascuna classe $c$ usando la frequenza delle feature in tutte le *altre* classi ($\bar{c}$), risultando molto più stabile del Multinomial NB standard su testi brevi.
5. **LightGBM (`stylo_lgbm`):** addestrato sulle **sole 198 feature stilometriche** non scalate. A differenza dei modelli lineari, gli alberi decisionali catturano facilmente soglie nette e interazioni non lineari (es. *"se `em_dash == 0` e `colon_per_100w < 0.3`, allora probabilmente `gemini-*`"*).

---

## 5. Metrica di valutazione e Diagnosi dei Risultati

### 5.1 Balanced Accuracy

La competizione valuta le predizioni tramite **Balanced Accuracy**:

$$\text{Balanced Accuracy} = \frac{1}{K} \sum_{k=1}^{K} \text{Recall}_k = \frac{1}{K} \sum_{k=1}^{K} \frac{\text{TP}_k}{\text{TP}_k + \text{FN}_k}$$

Ogni modello LLM (con $K = 18$) pesa esattamente $1/18$ sul punteggio finale: trascurare un singolo modello difficile abbassa direttamente la media. Una baseline casuale uniforme ottiene $1/18 \approx 0.0556$.

### 5.2 Analisi dei risultati osservati (`outputs/baseline/cv_results.json`)

![Performance Baseline e Recall per Modello](docs/images/cv_and_error_analysis.png)

Dall'esecuzione completa 5-fold `GroupKFold(prompt_id)` salvata in `outputs/baseline/cv_results.json`:
- La combinazione di TF-IDF + stilometria fa crescere nettamente la Balanced Accuracy rispetto ai singoli blocchi (`tfidf_cnb`: `0.2559`, `tfidf_sgd_log` solo TF-IDF: `0.2960`, `stylo_lgbm` sola stilometria: `0.3034` $\rightarrow$ `tfidf_stylo_lsvc`: `0.3778`).
- **Accuratezza di famiglia vs esatta:** per `tfidf_stylo_lsvc`, l'accuratezza esatta è `0.3779`, ma l'**accuratezza a livello di famiglia è `0.6925`** (~69.2%).
- **Dove si concentrano gli errori:** il **50.6%** di tutti gli errori avviene **all'interno della stessa famiglia** (modelli fratelli), come visibile lungo i blocchi diagonali della matrice di confusione.

![Matrice di Confusione Baseline 5-Fold](docs/images/confusion_matrix_baseline.png)

Le coppie più confuse sono infatti modelli della stessa famiglia o con tipografia quasi identica:
- `gemini-3.8-flash` $\leftrightarrow$ `gemini-3.7-flash` (88 errori incrociati totali) e `gemini-3.6-flash`;
- `glm-5.3` $\leftrightarrow$ `glm-5.3-flash` (54 errori incrociati);
- triangolo `gpt-5.6-luna` / `gpt-5.6-sol` / `gpt-5.6-terra`;
- cross-famiglia principale: `claude-fable-5` $\leftrightarrow$ `glm-5.3-flash` / `glm-5.3` (entrambe usano em-dash senza spazi e virgolette dritte).

---

## 6. Collegamento diretto Teoria $\rightarrow$ Pratica

| Concetto teorico | Implementazione nel codice | File / Funzione |
| :--- | :--- | :--- |
| **Split senza topic leakage** | Raggruppamento su `prompt_id` (`GroupKFold` / `StratifiedGroupKFold`) con assert di disgiunzione | `src/train_baseline.py` (`main`), `notebooks/new_baseline_self.ipynb` (cella 1) |
| **4 viste TF-IDF pesate** | `word_lower` (1.0), `word_punct_cased` (1.15), `char_cased` (1.25), `char_wb` (0.9) con `sublinear_tf=True` | `src/train_baseline.py` (`build_tfidf_views`, `fit_transform_views`) |
| **Entropia caratteri & TTR** | Shannon entropy in bit e ricchezza lessicale normalizzata | `src/features.py` (`_char_entropy`, `extract_stylometric_features`) |
| **Impronte tipografiche e sintattiche** | Conteggi/tassi per 100 parole di em-dash spaziati/non spaziati, virgolette, pattern retorici e 88 function words | `src/features.py` (`extract_stylometric_features`) |
| **Fusione geometrica Sparse + Dense** | `StandardScaler` + `np.clip(..., -6, 6)` + `* 0.08` + `scipy.sparse.hstack` | `src/train_baseline.py` (`main`), `notebooks/new_baseline_self.ipynb` (cella 2) |
| **Dual Ridge Kernel Trick ($N \times N$)** | Gram matrix $K_{\text{tr}}, K_{\text{va}}$ + `np.linalg.solve` con $\alpha = 1.5$ | `src/train_baseline.py` (`fit_predict_dual_ridge`) |
| **Calibrazione margini SVM / Ridge** | Softmax con temperatura $\text{softmax}(z / T)$ ($T=0.35$ per LinearSVC, $T=0.18$ per Ridge) | `src/train_baseline.py` (`temperature_softmax`) |
| **Alberi su stilometria non lineare** | LightGBM multiclasse sulle 198 feature dense grezze | `src/train_baseline.py` (`main`), `notebooks/new_baseline_self.ipynb` (cella 2) |
| **Error analysis per famiglia** | Confronto tra `balanced_accuracy_score`, `recall_score` per classe e `get_family` | `src/train_baseline.py` (`get_family`, `main`), `notebooks/new_baseline_self.ipynb` (cella 2) |
