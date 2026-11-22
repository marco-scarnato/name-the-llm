# Piano Evolutivo — Da Baseline (~40%) a Soluzione da Podio (80%+) su *Name That LLM*

Questo documento raccoglie il piano teorico e strategico per portare la nostra pipeline dall'attuale baseline (**~40% Balanced Accuracy** sui 18 modelli, ~72% sulle famiglie) verso il livello delle migliori soluzioni in leaderboard (**80%+ Balanced Accuracy esatta sui singoli modelli**).

Ogni scelta architetturale è motivata dal punto di vista matematico e sperimentale, collegata alla letteratura scientifica recente e accompagnata da esempi pratici concreti sul dataset `name-that-llm`.

---

## 1. Diagnosi del Gap: perché siamo al ~40% e cosa serve per arrivare all'80%+

La nostra baseline (`TF-IDF 4 viste + 198 feature stilometriche + Ensemble lineare/GBDT`) ha già dimostrato due fatti fondamentali:
1. Le **famiglie** sono parzialmente separabili già con segnali superficiali (**~71–72% Family-level accuracy**).
2. Oltre **metà di tutti gli errori (>50%)** avviene **tra modelli fratelli** della stessa famiglia (`gemini-3.6/3.7/3.8-flash`, `gpt-5.6-luna/sol/terra`, `claude-opus-4-6/4-8/5`, `glm-5.3/5.3-flash`).

### I 4 colli di bottiglia strutturali della baseline attuale

| # | Limite della baseline attuale | Perché blocca il punteggio attorno al ~40% | Come lo superiamo nel piano evolutivo |
| :---: | :--- | :--- | :--- |
| **1** | **Rappresentazione bag-of-n-grams (TF-IDF)** | Non coglie sintassi profonda, ritmo semantico, scelte lessicali contestuali e micro-tono che distinguono modelli fratelli addestrati su dati simili. | **Fine-tuning di LLM Decoder (7B–14B con QLoRA/LLM2Vec)** + **Encoder moderni (`DeBERTa-v3-large`, `ModernBERT-large`)**. |
| **2** | **Assenza di segnale probabilistico (Surprisal)** | Non misura *quanto è probabile* ogni token del testo sotto la distribuzione reale di diversi LLM. | **Observer LLMs (`Sniffer`, `Binoculars`, `Fast-DetectGPT`)**: profili di log-probabilità, curvatura e cross-perplexity. |
| **3** | **Training riga-per-riga che ignora la griglia $150 \times 18$** | La Cross-Entropy standard spreca capacità per filtrare il rumore tematico del prompt invece di isolare lo stile puro. | **Supervised Contrastive Learning controllato per contenuto (`CISR` / `SupCon`)** con hard negative dallo stesso `prompt_id`. |
| **4** | **Decisione indipendente (`argmax` grezzo)** | Non ottimizza la metrica **Balanced Accuracy**, ignora la calibrazione delle classi difficili e non sfrutta la struttura globale/a griglia del test set. | **Temperature Scaling + Stacking gerarchico + Post-processing (Optimal Transport / Sinkhorn + verifica Test-Time Prompt Clustering & Hungarian)**. |

### Stima teorica del salto cumulativo (Waterfall 40% $\rightarrow$ 80%+)

> I range indicano contributi incrementali realistici attesi su **5-fold `StratifiedGroupKFold(prompt_id)`**, non valori garantiti: ogni step va promosso **solo** se aumenta la CV rigorosa.

| Fase | Componente aggiunto | Balanced Accuracy attesa (CV) | Salto principale |
| :--- | :--- | :---: | :--- |
| **Stato attuale** | Multi-View TF-IDF + 198 feature stilometriche + Linear/LGBM | **~39–40%** | Base ortogonale veloce |
| **Fase 1** | Encoder Bidirezionali (`DeBERTa-v3-large`, `ModernBERT-large`) + AWP + Head Stilometrica | **~52–60%** | Cattura contesto, sintassi e framing retorico |
| **Fase 2** | **Observer LLMs** (Log-prob, Curvatura Fast-DetectGPT, Binoculars, Sniffer) + CatBoost/LGBM | **~55–65%** *(singolo ramo)* | Segnale probabilistico ortogonale ai classificatori |
| **Fase 3** | **Decoder LLMs 7B–14B con QLoRA + Unmasking Bidirezionale (`LLM2Vec`)** (2–3 famiglie) | **~66–75%** *(singolo ramo)* | Sensibilità nativa alle idiosincrasie di distribuzione dei token |
| **Fase 4** | **Training Contrastivo sulla griglia $150 \times 18$** (`SupCon` / `CISR` con hard negative intra-prompt) | **+2–4%** su ogni backbone neurale | Rimuove il rumore del prompt e separa i modelli fratelli |
| **Fase 5** | **Specialisti Intra-Famiglia + Ensemble Eterogeneo Calibrato (Stacking Livello 2)** | **~74–79%** | Combina 5 viste completamente diverse (sparse, encoder, decoder, surprisal, specialisti) |
| **Fase 6** | **Post-Processing Balanced Accuracy (Prior/Sinkhorn) + Verifica Test-Time Clustering/Hungarian** | **~78–83%+** | Ottimizza direttamente la metrica e risolve i pareggi tra fratelli |

---

## 2. Architettura Target End-to-End

Perché questa architettura è la più forte possibile per **Name That LLM**?  
Perché in problemi con **pochi campioni di training** ($N = 2.699$, appena 150 testi per classe) e **18 classi molto fini** (modelli fratelli), **nessun singolo modello** riesce da solo a raggiungere l'80% senza overfitting. La vittoria nasce dalla combinazione di **5 segnali matematicamente ortogonali** + **sfruttamento della struttura a griglia** + **post-processing mirato alla Balanced Accuracy**.

```mermaid
flowchart TB
    subgraph L0["Livello 0 — Validazione Unificata (Zero Leakage)"]
        F["5-Fold StratifiedGroupKFold su prompt_id condiviso da TUTTI i modelli"]
    end

    subgraph L1["Livello 1 — 5 Famiglie di Modelli Ortogonali (OOF 2699 x 18)"]
        A["Ramo A: Sparse + Stilometria Evoluta<br/>TF-IDF + POS n-gram + Unicode + Linear/SVM"]
        B["Ramo B: Encoder Bidirezionali<br/>DeBERTa-v3-large + ModernBERT-large<br/>(AWP + LLRD + Attention Pooling)"]
        C["Ramo C: Decoder LLM 7B-14B (QLoRA)<br/>Qwen2.5/3 + Gemma-2/3 + Llama-3.1<br/>(Bidirectional Unmasking + Prompt Hard-Neg SupCon)"]
        D["Ramo D: Observer LLMs (Surprisal)<br/>PPL + Binoculars + Fast-DetectGPT + Sniffer<br/>-> CatBoost / LightGBM / MLP"]
        E["Ramo E: Specialisti Intra-Famiglia<br/>Classifier dedicati su Gemini / GPT-5.6 / Claude / GLM"]
    end

    subgraph L2["Livello 2 — Calibrazione & Meta-Stacking (Nested GroupKFold)"]
        CAL["Temperature Scaling per singolo modello (ottimizza Log-Loss / ECE)"]
        META["Meta-Learner Regolarizzato (Log-Prob Stacking + Dirichlet Blend + Gerarchia Famiglia x Modello)"]
    end

    subgraph L3["Livello 3 — Post-Processing per Balanced Accuracy"]
        PP1["Ottimizzazione Prior / Moltiplicatori di classe (Nested CV)"]
        PP2["Optimal Transport (Sinkhorn) + Verifica Test-Time Prompt Clustering & Hungarian"]
        OUT["Predizione Finale (18 classi) -> submission.parquet"]
    end

    F --> A & B & C & D & E
    A & B & C & D & E --> CAL
    CAL --> META
    META --> PP1 --> PP2 --> OUT
```

---

## 3. Piano Teorico Dettagliato — I 7 Step Evolutivi

### Step 1 — Protocollo Sperimentale Unificato e Ottimizzazione della Log-Loss

#### Perché è la base di tutto
Con soli 150 prompt unici nel training set, una variazione di $\pm 0.01$ su un singolo split 80/20 (`valid_df`, 30 prompt) corrisponde a soli **5 testi** e può essere puro rumore statistico. Inoltre, per costruire un ensemble vincente non basta massimizzare l'`argmax`: servono **probabilità ben calibrate**.

#### Cosa fare
1. **Fissare una sola volta gli stessi 5 fold** (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` raggruppato per `prompt_id`) salvati in un file `folds.csv`. Ogni modello futuro deve produrre un array OOF di forma `(2699, 18)` sugli stessi identici fold.
2. **Tracciare 4 metriche per ogni esperimento:**
   - **OOF Balanced Accuracy** (metrica ufficiale della competizione);
   - **OOF Multi-Class Log-Loss** (misura la qualità delle probabilità, fondamentale per lo stacking);
   - **Family-level Accuracy** e **Within-Family Accuracy** (per sapere se il miglioramento separa famiglie o fratelli);
   - **ECE** (*Expected Calibration Error*, Guo et al., 2017) per verificare se il modello è *overconfident*.

---

### Step 2 — Fine-Tuning di Encoder Bidirezionali (`DeBERTa-v3-large`, `ModernBERT-large`)

#### Teoria e motivazione
A differenza di TF-IDF, un Transformer encoder bidirezionale applica *self-attention* su tutto il paragrafo contemporaneamente: coglie relazioni sintattiche a lungo raggio (come un modello apre una premessa nella frase 1 e la chiude con un ribaltamento retorico nella frase 5) e sfumature di registro lessicale.

- **DeBERTa-v3-large** (He et al., 2021) usa *disentangled relative positional attention* (separa contenuto e posizione relativa) e pre-training *Replaced Token Detection* (RTD, stile ELECTRA), che lo rende sensibilissimo alla "naturalezza" e alla scelta locale delle parole — proprietà ideale per il rilevamento di stile LLM.
- **ModernBERT-large** (Warner et al., 2024) porta Rotary Positional Embeddings (RoPE), GeGLU, unpadding e un tokenizer moderno addestrato su 2 trilioni di token recenti (inclusi codice e testi moderni del 2024), offrendo forte diversità architetturale rispetto a DeBERTa.

#### Il rischio su $N = 2.699$ e come risolverlo teoricamente
Un encoder da 300–435M parametri memorizza 2.160 testi in 2 epoche. Per estrarre generalizzazione reale su prompt mai visti servono 5 tecniche standard da Kaggle Grandmaster:
1. **Preservazione rigorosa della tipografia nel tokenizer:** **mai** applicare lowercase, rimozione accenti o normalizzazione Unicode; verificare che `—`, `–`, `’`, `“`, `”` non vengano mappati in `[UNK]` (in caso contrario, mapparli a token speciali dedicati come `<EM_SP>`, `<EM_NOSP>`, `<CURLY_SQ>`, `<CURLY_DQ>`!).
2. **LLRD (*Layer-wise Learning Rate Decay*):** learning rate più basso negli strati profondi (es. $\eta_l = \eta_{\text{top}} \cdot \gamma^{L - l}$ con $\gamma \approx 0.90\text{--}0.95$) per non distruggere le rappresentazioni linguistiche pre-addestrate.
3. **Attention Pooling + Fusione Stilometrica:** invece del solo vettore `[CLS]`, si usa un **Weighted/Attention Pooling** sugli ultimi 4 hidden states concatenato alle nostre **198 feature stilometriche** prima della testa lineare di classificazione.
4. **Multi-Sample Dropout:** 5 rami di Dropout paralleli ($p = 0.1 \dots 0.5$) prima del layer lineare finale, mediati in forward — accelera la convergenza e riduce la varianza.
5. **AWP (*Adversarial Weight Perturbation*, Wu et al., 2020):** dalla seconda epoca in poi, perturba i pesi del modello nella direzione di massima salita della loss ($\Delta w = \epsilon \frac{\nabla_w \mathcal{L}}{\|\nabla_w \mathcal{L}\|}$) costringendo l'ottimizzatore a trovare **minimi piatti** (*flat minima*), che generalizzano molto meglio su prompt mai visti.

#### Esempio pratico
Su `gemini-3.6-flash` vs `gemini-3.7-flash` vs `gemini-3.8-flash` (dove `em_dash` è 0 per tutti e tre), TF-IDF confonde i tre modelli quasi a caso (~40% recall). Un encoder bidirezionale con Attention Pooling percepisce invece la progressione del discorso: frasi più asciutte e compatte in `3.8-flash`, strutture esplicative più articolate in `3.7-flash`, e una diversa densità di clausole subordinate in `3.6-flash`.

---

### Step 3 — Il Vero Game-Changer: Decoder LLM (7B–14B) con QLoRA & Unmasking Bidirezionale (`LLM2Vec`)

#### Perché i Decoder LLM superano gli Encoder classici nell'Authorship Attribution
Il paper **Idiosyncrasies in Large Language Models** (Sun et al., ICML 2025, `arXiv:2502.12150`) ha dimostrato un risultato decisivo: classificatori basati su **backbone LLM decoder (7B–9B+)** raggiungono oltre il **97% di accuracy** nel distinguere 5 LLM frontier (ChatGPT, Claude, Gemini, Grok, DeepSeek), superando nettamente sia feature stilometriche sia encoder piccoli.

Le ragioni teoriche sono tre:
1. **Conoscenza implicita della distribuzione dei token:** un modello da 7B–14B pre-addestrato su trilioni di token codifica internamente le sottili probabilità condizionali $P(x_t \mid x_{<t})$ della prosa moderna. Quando legge un paragrafo di `gpt-5.6-sol` o `claude-opus-5`, le sue attivazioni interne reagiscono immediatamente a micro-pattern sintattici e lessicali invisibili a un encoder da 300M parametri.
2. **Sensibilità alle preferenze semantiche latenti:** Sun et al. (2025) mostrano che le idiosincrasie di un LLM non vivono solo nella punteggiatura, ma anche nelle **scelte di framing semantico** (quali metafore sceglie, quale esempio porta per spiegare un concetto, in che ordine espone causa ed effetto).
3. **Trasformazione in Encoder Bidirezionale (`LLM2Vec`, BehnamGhader et al., 2024):** i decoder usano attenzione causale (ogni token vede solo il passato). Rimuovendo la maschera causale (o combinando mean pooling + last-token pooling) durante il fine-tuning LoRA, ogni token del paragrafo osserva sia l'inizio sia la chiusura del testo.

#### Come addestrarli con risorse limitate (QLoRA — Dettmers et al., 2023)
Con **QLoRA** (pesi base quantizzati a 4-bit NormalFloat `NF4` + adattatori LoRA in `bf16`/`fp16` di rango $r \in \{16, 32\}$ su `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), un modello da **7B–9B** si addestra tranquillamente su una singola GPU Kaggle (`T4 16GB` o `P100 16GB`, o ancora meglio `2x T4`) in ~15–25 minuti per fold (dato che i nostri testi sono brevi, ~150–300 token!).

#### Perché servono almeno 2–3 backbone di famiglie diverse
- **`Qwen2.5-7B` / `Qwen3-8B` / `Qwen2.5-14B`**: vocabolario BPE e pre-training molto vicini all'ecosistema asiatico (`qwen3.8-max`, `glm-5.3*`, `kimi-k3`).
- **`Gemma-2-9B` / `Gemma-3-12B`**: architettura e tokenizer Google (SentencePiece), eccezionale sensibilità nel discriminare la famiglia `gemini-3.*`.
- **`Llama-3.1-8B` / `Mistral-Nemo-12B`**: terza famiglia indipendente di tokenizer e pre-training per massima diversità dell'ensemble.

> **Nota pratica sul prompting nella classificazione:** oltre alla testa lineare sull'ultimo token / pooling, è molto efficace precedere il testo con un prefisso fisso leggero (es. `"Analyze the writing style, syntax, punctuation, and phrasing of the following paragraph to identify its author LLM:\n\n" + text`) così i layer pre-addestrati dell'LLM "attivino" subito i circuiti di analisi stilistica fin dal primo step di fine-tuning!

---

### Step 4 — Sfruttare la Griglia $150 \times 18$ in Training: Contrastive Learning Controllato per Contenuto (`CISR` / `SupCon`)

#### L'intuizione chiave specifica di *Name That LLM*
In `train.csv` abbiamo un **corpus parallelo perfetto**: 150 prompt, ciascuno risposto da tutti i 18 modelli.  
In un training standard con batch casuali, il modello vede un solo testo di un prompt per volta e rischia di associare involontariamente caratteristiche del topic al modello.

Il paper **Same Author or Just Same Topic?** (Wegmann et al., RepL4NLP @ ACL 2022, `arXiv:2204.04907`) dimostra che per ottenere rappresentazioni di **stile puro indipendente dal contenuto**, bisogna controllare esplicitamente il topic durante il training contrastivo.

#### Come funziona matematicamente (Batch-by-Prompt + Hard-Negative SupCon)
Costruiamo ogni mini-batch campionando $P$ prompt interi (es. $P = 2$ prompt $\times 18$ modelli $= 36$ testi per batch, o via gradient accumulation / memory bank).  
Sia $z_i \in \mathbb{R}^d$ l'embedding $L_2$-normalizzato del testo $i$ (prodotto da Qwen/Gemma/DeBERTa) con etichetta modello $y_i$ e prompt $p_i$.

Definiamo la **loss composita**:

$$\mathcal{L}_{\text{tot}} = \mathcal{L}_{\text{CE}}(x_i, y_i) + \lambda \, \mathcal{L}_{\text{SupCon}}^{\text{hard}}(z_i)$$

dove nella **Supervised Contrastive Loss** (Khosla et al., NeurIPS 2020, `arXiv:2004.11362`):
- **Positivi** per l'ancora $(p_i, y_i)$: tutti i testi $j$ con **stesso modello** ($y_j = y_i$) ma **prompt diverso** ($p_j \neq p_i$) $\rightarrow$ forza lo spazio latente a raggruppare lo stile del modello attraverso argomenti diversi.
- **Hard Negatives pesati**: tutti i testi $k$ con **modello diverso** ($y_k \neq y_i$) sullo **stesso identico prompt** ($p_k = p_i$) $\rightarrow$ poiché l'argomento è identico tra $i$ e $k$, l'unico modo per separarli nel prodotto scalare $z_i^\top z_k$ è **eliminare completamente il segnale tematico** e amplificare le micro-differenze stilistiche!

$$\mathcal{L}_{\text{SupCon}}^{\text{hard}}(i) = -\frac{1}{|P(i)|} \sum_{j \in P(i)} \log \frac{\exp(z_i^\top z_j / \tau)}{\sum_{a \neq i} w_{ia} \exp(z_i^\top z_a / \tau)}, \qquad w_{ia} = \begin{cases} \beta > 1 & \text{se } p_a = p_i \text{ e } y_a \neq y_i \text{ (same-prompt hard negative)} \\ 1 & \text{altrimenti} \end{cases}$$

```mermaid
flowchart LR
    subgraph BEFORE["Spazio Latente Standard (solo Cross-Entropy)"]
        T1["Prompt p081: linguaggio<br/>(claude-fable-5, glm-5.3-flash, gpt-5.6-sol vicini per TOPIC)"]
        T2["Prompt p120: cosmologia<br/>(tutti i modelli raggruppati per TOPIC)"]
    end

    subgraph AFTER["Spazio Latente con Hard-Negative SupCon (CISR)"]
        S1["Cluster Stile: claude-fable-5<br/>(p081 + p120 + ... vicini)"]
        S2["Cluster Stile: glm-5.3-flash<br/>(respinto da claude-fable-5 su p081!)"]
        S3["Cluster Stile: gpt-5.6-sol<br/>(separato da gpt-5.6-luna su p081!)"]
    end

    BEFORE -->|"Positivi: stesso modello, prompt diverso<br/>Hard Neg: stesso prompt, modello diverso (peso beta)"| AFTER
```

#### Esempio pratico
Prendiamo `p081` (*dying languages*). Nella baseline attuale, `claude-fable-5` e `glm-5.3-flash` vengono spesso confusi (23 errori) perché condividono topic, em-dash non spaziati e virgolette dritte. Mettendoli **nello stesso batch** come *hard negative* con peso $\beta = 2.0$, il gradiente costringe il backbone neurale a ignorare sia il tema linguistico sia i tratti condivisi e a isolare la sottile cadenza sintattica che distingue Claude da GLM.  
**Vantaggio decisivo:** `prompt_id` viene usato **solo nel calcolo della loss in training** — a inferenza su `test.csv` il modello classifica singoli testi senza bisogno di `prompt_id`!

---

### Step 5 — Impronte Probabilistiche / Surprisal con Observer LLMs (`Sniffer`, `Binoculars`, `Fast-DetectGPT`)

#### Teoria: come fare *Origin Tracing* anche su modelli Black-Box
I 18 modelli target sono proprietari o non disponibili in locale. Tuttavia, la letteratura dimostra che è possibile risalire al modello generatore osservando la **geometria delle log-probabilità** di un testo attraverso una batteria di **LLM open-weight "osservatori"** $\{O_1, O_2, \dots, O_M\}$ (es. `Qwen2.5-3B/7B`, `Gemma-2-2B/9B`, `Llama-3.1-8B`, `GLM-4-9B`, `Mistral-7B`).

Per ogni testo $x = (x_1, \dots, x_L)$ e ogni osservatore $O_m$, con **un solo forward pass** (senza generare nulla!) otteniamo l'intera matrice dei logit $z_t \in \mathbb{R}^{|V|}$ per ogni posizione $t$ e quindi la distribuzione $P_{O_m}(\cdot \mid x_{<t})$. Da questa estraiamo **4 famiglie di feature probabilistiche SOTA**:

1. **Statistiche di Surprisal (Negative Log-Likelihood):**
   $$\ell_t^{(m)} = -\log P_{O_m}(x_t \mid x_{<t})$$
   Calcoliamo media (log-perplexity), deviazione standard (*burstiness* probabilistica), skewness, quantili (10%, 25%, 50%, 75%, 90%), surprisal medio nella prima frase vs ultima frase, surprisal sui token di punteggiatura e **rank medio/log-rank** del token scelto ($r_t = \text{rank}(x_t)$).
2. **Curvatura di Probabilità Condizionale (`Fast-DetectGPT`, Bao et al., ICLR 2024, `arXiv:2310.05130`):**
   Misura se il testo sceglie sistematicamente token con log-probabilità più alta rispetto alla media attesa $\tilde{\mu}_t = \mathbb{E}_{w \sim P_{O_m}(\cdot \mid x_{<t})}[\log P_{O_m}(w \mid x_{<t})]$ (cioè l'entropia negativa $-H_t$):
   $$d(x; O_m) = \frac{\sum_{t=1}^{L} \left(\log P_{O_m}(x_t \mid x_{<t}) - \tilde{\mu}_t\right)}{\sqrt{\sum_{t=1}^{L} \tilde{\sigma}_t^2}}$$
   Un solo forward pass fornisce $\tilde{\mu}_t$ e $\tilde{\sigma}_t^2$ analiticamente (340$\times$ più veloce di DetectGPT)! Modelli con temperature di campionamento o RLHF diversi mostrano **curvature molto diverse**.
3. **Contrasto Base vs Instruct (`Binoculars`, Hans et al., ICML 2024, `arXiv:2401.12070`):**
   Usando una coppia $(O_{\text{base}}, O_{\text{instruct}})$ della stessa famiglia (es. `Gemma-2-2B` e `Gemma-2-2B-it`), il rapporto tra perplexity e cross-perplexity:
   $$B(x) = \frac{\log \text{PPL}(x; O_{\text{base}})}{\log \text{X-PPL}(x; O_{\text{base}}, O_{\text{instruct}})}$$
   **cancella l'effetto della difficoltà del prompt** (un argomento tecnico raro alza sia il numeratore che il denominatore!) e isola il grado di allineamento RLHF/post-training del testo.
4. **Contrasti Cross-Observer (`Sniffer`, Li et al., 2023, `arXiv:2304.14072`):**
   Le differenze e i rapporti tra osservatori diversi — es. $\log \text{PPL}_{\text{Qwen}}(x) - \log \text{PPL}_{\text{Gemma}}(x)$, $\log \text{PPL}_{\text{GLM}}(x) - \log \text{PPL}_{\text{Llama}}(x)$ — creano una "triangolazione" nello spazio dei modelli.

#### Esempio pratico
Un testo generato da `qwen3.8-max` avrà tipicamente una perplexity relativa molto più bassa sotto l'osservatore open-weight `Qwen2.5` rispetto a `Gemma-2`, e una specifica firma di curvatura `Fast-DetectGPT`; viceversa un testo di `gemini-3.7-flash` sarà relativamente meno sorprendente per `Gemma-2` che per `GLM-4`. Combinando ~150–250 feature da 4–5 osservatori con le nostre 198 feature stilometriche + POS-tag n-gram dentro **CatBoost** e **LightGBM**, otteniamo un ramo tabellare potentissimo e **totalmente ortogonale** ai Transformer fine-tuned!

---

### Step 6 — Specialisti Intra-Famiglia & Stacking Calibrato (Livello 2)

#### Perché servono Specialisti Intra-Famiglia
Quando un classificatore 18-classi viene addestrato globalmente, gran parte della capacità dei pesi serve a separare macro-famiglie (Google vs Anthropic vs OpenAI). Una volta che sappiamo con probabilità $0.95$ che un testo è `gpt-5.6-*`, il vero problema diventa un task a **3 classi**: `gpt-5.6-luna` vs `gpt-5.6-sol` vs `gpt-5.6-terra`.

Sfruttando la legge della probabilità totale per famiglie disgiunte:

$$P(m \mid x) = P(\text{fam}(m) \mid x) \cdot P(m \mid \text{fam}(m), x)$$

possiamo addestrare **classificatori specialisti** (sia TF-IDF/stilometria/surprisal sia LoRA leggeri) su 4 sotto-problemi mirati:
1. **Specialista Anthropic** (5 classi: `claude-fable-5`, `opus-4-6`, `opus-4-8`, `opus-5`, `sonnet-5`)
2. **Specialista Google** (4 classi: `gemini-3.1-pro-preview`, `3.6-flash`, `3.7-flash`, `3.8-flash`)
3. **Specialista OpenAI** (5 classi: `gpt-5.5`, `5.6-luna`, `5.6-sol`, `5.6-terra`, `gpt-6-astra`)
4. **Specialista GLM + Claude-Fable** (binario/ternario mirato alla confusione cross-famiglia `glm-5.3` / `glm-5.3-flash` / `claude-fable-5`)

#### Calibrazione + Stacking senza Overfitting
Prima di combinare i 5 rami (A, B, C, D, E):
1. **Temperature Scaling individuale** (Guo et al., ICML 2017, `arXiv:1706.04599`): per ogni modello $m$, si trova un singolo scalare $T_m > 0$ che minimizza la **Log-Loss OOF**:
   $$\tilde{P}^{(m)}(y \mid x) = \text{softmax}\!\left(\frac{\log P^{(m)}(y \mid x)}{T_m}\right)$$
   Questo garantisce che nessun modello troppo "sicuro" (es. un LLM fine-tuned con probabilità 0.999) schiacci un modello più conservativo ma prezioso (es. CatBoost su Observer features).
2. **Meta-Learner di Livello 2 con Nested GroupKFold:**
   - Input del meta-learner: le **log-probabilità calibrate** di tutti i modelli Livello 1 + le probabilità condizionali degli Specialisti Intra-Famiglia + statistiche di accordo/entropia tra i modelli (es. varianza delle probabilità predette).
   - Modelli di stacking raccomandati (tutti altamente regolarizzati per $N = 2.699$): **Ridge/Logistic Regression su log-probabilità**, **Dirichlet/Optuna weighted geometric mean** ($\log P_{\text{ens}} = \sum_m w_m \log \tilde{P}^{(m)}$) e un piccolo **MLP/CatBoost** shallow.
   - **Regola ferrea:** i pesi di stacking vanno validati in **Nested GroupKFold** (fittati su 4 fold, valutati sul 5° fold) per misurare il vero guadagno senza overfitting!

---

### Step 7 — Post-Processing per Balanced Accuracy e Ipotesi Transduttiva sul Test Set

Questo è spesso lo step che separa un buon ~74–76% da un **80%+ da medaglia d'oro** nelle competizioni Kaggle. Va diviso in due livelli: uno **sempre sicuro** e uno **ad altissimo impatto ma subordinato a verifica rigorosa**.

#### 7.1 Ottimizzazione diretta per Balanced Accuracy (Sempre applicabile)
La regola di Bayes per l'accuracy standard è $\arg\max_k P(y=k \mid x)$, ma nella **Balanced Accuracy** errori sulle classi "difficili" (che un modello tende a sotto-predire, come `claude-fable-5` o `gpt-5.6-sol`) costano esattamente quanto errori sulle classi "facili" (`gemini-3.1-pro-preview`).

1. **Class Multipliers (Prior Tuning):**
   $$\hat{y}_i = \arg\max_{k \in \{1,\dots,18\}} \left(w_k \cdot P_{i,k}\right)$$
   dove i pesi $w_k > 0$ (ottimizzati via Coordinate Ascent / Nelder-Mead in **Nested CV** con regolarizzazione verso $w_k = 1$) correggono il bias di frequenza delle predizioni.
2. **Optimal Transport / Sinkhorn-Knopp Scaling** (Cuturi, NeurIPS 2013, `arXiv:1306.0895`):
   Se il test set nascosto è bilanciato tra i 18 modelli (come `train.csv`, dove ogni classe vale $\frac{1}{18}$), possiamo trasformare la matrice delle probabilità di test $P \in \mathbb{R}^{N_{\text{test}} \times 18}$ nella matrice doppiamente normalizzata più vicina in divergenza KL tramite iterazioni di **Sinkhorn-Knopp**:
   - Normalizza alternativamente le righe a somma $1$ (ogni testo ha 1 modello) e le colonne a somma $N_{\text{test}} / 18$ (ogni modello appare circa lo stesso numero di volte), applicando una temperatura $\tau$ morbida (*Soft Sinkhorn*) per evitare forzature estreme se il test set ha leggere variazioni di bilanciamento!

#### 7.2 Ipotesi ad Altissimo Impatto: Test-Time Prompt Clustering + Hungarian Assignment & Prompt-Relative Features

> **Ipotesi strutturale da verificare con rigore scientifico!**  
> `train.csv` è costruito come **150 prompt $\times$ 18 modelli = 2.699 testi**.  
> Il test set nascosto di Kaggle ha **~4.000 testi** ($\approx 222 \times 18 = 3.996$).  
> **Domanda chiave:** anche il test set nascosto è composto da ~222 prompt mai visti, ciascuno risposto **una volta da ciascuno dei 18 modelli**?

Se l'ipotesi è vera, **anche senza avere la colonna `prompt_id` in `test.csv`**, possiamo ricostruire i cluster dei prompt direttamente dai testi di test usando un embedding semantico denso (es. `bge-large` / `e5-large` / `TF-IDF cosine` — proprio ciò che cattura il *topic*!):

```mermaid
flowchart LR
    T["~4.000 testi di test.csv<br/>(senza prompt_id)"] --> EMB["Embedding Semantico di Topic<br/>(es. BGE/E5/TF-IDF)"]
    EMB --> CLU["Clustering Non Supervisionato<br/>(verifica: cluster netti di dimensione ~18?)"]
    CLU -->|"NO (struttura non a griglia)"| SAFE["Fallback automatico:<br/>Soft Sinkhorn globale + Class Multipliers"]
    CLU -->|"SI (cluster puri di dim. ~18)"| REL["1. Prompt-Relative Z-Scoring<br/>(rimuove varianza del prompt da PPL e stilometria)"]
    REL --> HUN["2. Linear Sum Assignment (Hungarian)<br/>max sum_i log P(i, pi(i)) su matrice 18x18"]
    HUN --> WIN["Risoluzione esatta dei pareggi intra-famiglia!"]
```

**Esempio numerico concreto dell'Algoritmo Ungherese (Kuhn-Munkres / `scipy.optimize.linear_sum_assignment`):**  
Supponiamo che sul cluster del prompt nascosto $p_{\text{test}}$, il nostro ensemble restituisca per due testi $A$ e $B$ della famiglia `gpt-5.6`:

| Testo | $P(\text{gpt-5.6-sol})$ | $P(\text{gpt-5.6-luna})$ | `argmax` indipendente | Assegnamento Ungherese ($\max \sum \log P$) |
| :---: | :---: | :---: | :---: | :---: |
| **Testo A** | `0.48` | `0.46` | `gpt-5.6-sol` ❌ | **`gpt-5.6-luna`** ✅ |
| **Testo B** | `0.86` | `0.10` | `gpt-5.6-sol` ✅ | **`gpt-5.6-sol`** ✅ |

- Con `argmax` indipendente il modello predice due volte `gpt-5.6-sol` (sbagliando A).
- Con l'**Algoritmo Ungherese**, sapendo che nel cluster del prompt $p_{\text{test}}$ ogni modello compare una sola volta:
  - Assegnare $(A \to \text{sol}, B \to \text{luna})$ ha log-verosimiglianza $\ln(0.48) + \ln(0.10) = -3.04$;
  - Assegnare $(A \to \text{luna}, B \to \text{sol})$ ha log-verosimiglianza $\ln(0.46) + \ln(0.86) = -0.93$ (**molto più alto!**) $\rightarrow$ risolve entrambi correttamente!

**Come validarlo in sicurezza (Zero Azardo!):**
1. **Validazione locale su `valid_df`:** nascondiamo `prompt_id` sui 539 testi di `valid_df` (30 prompt), eseguiamo il clustering puramente semantico e misuriamo (a) la purezza dei cluster ricostruiti rispetto ai veri `prompt_id`, e (b) il guadagno reale in Balanced Accuracy di **Prompt-Relative Z-Scoring + Hungarian** rispetto all'`argmax`.
2. **Guardrail a runtime su Kaggle:** nel notebook di submission, controlliamo automaticamente la qualità dei cluster sul test nascosto (es. *silhouette score* e percentuale di cluster con dimensione $17\text{--}18$). Attiviamo Hungarian/Sinkhorn intra-cluster **solo** se la struttura a griglia viene confermata statisticamente; altrimenti fallback automatico a *Soft Sinkhorn* globale!

---

## 4. Strategia Hardware e Workflow Kaggle Offline

Il tuo ambiente locale (`GTX 1650 4 GB VRAM`, `16 GB RAM`) e le risorse gratuite Kaggle (`GPU T4 x2` / `P100 16 GB`, **internet disabilitato** in fase di submission) vanno orchestrati con una separazione netta tra **sviluppo/validazione**, **training pesante** e **inferenza offline**:

```mermaid
flowchart LR
    subgraph LOC["Locale (GTX 1650 4 GB / 16 GB RAM)"]
        L1["EDA, Feature Engineering Stilometrico & POS"]
        L2["Gestione 5-Fold CV unificata (folds.csv)"]
        L3["Modelli TF-IDF / Linear / LGBM / CatBoost"]
        L4["Stacking Livello 2, Calibrazione & Post-Processing su OOF"]
    end

    subgraph KTR["Kaggle Training Notebooks (GPU T4 x2 / P100, Internet ON)"]
        K1["Estrazione Feature Observer LLMs (PPL / Binoculars / Fast-DetectGPT)"]
        K2["Fine-Tuning 5-Fold: DeBERTa-v3-large & ModernBERT-large"]
        K3["Fine-Tuning 5-Fold QLoRA: Qwen2.5-7B/14B + Gemma-2-9B + Llama-3.1-8B"]
        K4["Esporta pesi LoRA + OOF .npy come Kaggle Dataset privato"]
    end

    subgraph KSUB["Kaggle Submission Notebook (GPU T4 x2, Internet OFF)"]
        S1["Carica pesi pre-addestrati dal Dataset privato"]
        S2["Inferenza Ensemble 5-Rami su ~4.000 testi nascosti"]
        S3["Stacking Calibrato + Post-Processing -> /kaggle/working/submission.parquet"]
    end

    LOC -->|"Codice & fold"| KTR
    KTR -->|"OOF .npy"| LOC
    KTR -->|"Pesi LoRA / Checkpoint"| KSUB
    LOC -->|"Pesi Stacking & Soglie"| KSUB
```

> **Perché il training NON va fatto dentro il notebook di submission:**  
> Addestrare 5 fold di un LLM 7B–14B con QLoRA richiede ore, mentre fare inferenza su ~4.000 brevi paragrafi (~200 token medi) con `vLLM` o PyTorch in `fp16`/`bf16` + batch size 32 richiede solo **3–6 minuti per modello** su `2x T4`! Salvando gli adattatori LoRA (pochi decine di MB ciascuno) in un Kaggle Dataset privato, il notebook di submission resta velocissimo, deterministico e 100% offline.

---

## 5. Roadmap Operativa per Ordine di Priorità (ROI)

Se vuoi studiare e implementare il piano nel modo più efficiente possibile, questo è l'ordine ottimale:

1. **Fase A — Infrastruttura OOF unificata (Locale):**
   - Salvare `folds.csv` (5-fold `StratifiedGroupKFold(prompt_id)`) e un protocollo comune per salvare ogni modello come `oof_<nome>.npy` $(2699 \times 18)$ + log di `Balanced Accuracy`, `Log-Loss`, `Family Accuracy`, `Within-Family Accuracy`.
   - Testare in locale la **validazione dell'ipotesi di Prompt Clustering + Hungarian** nascondendo `prompt_id` su `valid_df` (costo: 10 minuti di codice, potenziale informativo enorme!).
2. **Fase B — Potenziamento del Ramo Tabellare/Stilometrico (Locale):**
   - Aggiungere POS-tag n-gram (via `spacy` / `nltk`), statistiche sintattiche, feature di tokenizzazione (quanti token BPE produce il testo su tokenizer diversi!) e **Specialisti Intra-Famiglia** su TF-IDF + stilometria.
3. **Fase C — Primo Backbone Neurale: `DeBERTa-v3-large` & `ModernBERT-large` (Kaggle GPU):**
   - Pipeline pulita 5-fold con preservazione caratteri Unicode, LLRD, Attention Pooling + stilometria, Multi-Sample Dropout e AWP.
   - Verifica immediata dell'ensemble `Baseline + DeBERTa + ModernBERT`.
4. **Fase D — Observer LLMs / Surprisal Features (`Fast-DetectGPT` + `Binoculars` + `Sniffer`) (Kaggle GPU $\rightarrow$ Locale):**
   - Un solo notebook Kaggle estrae le feature di log-probabilità da 3–4 osservatori open-weight (`Qwen2.5`, `Gemma-2`, `Llama-3.1`, `GLM-4`) su `train.csv` e le salva in parquet; poi in locale iteri velocissimo su **CatBoost / LightGBM / MLP**!
5. **Fase E — Fine-Tuning Decoder LLMs (7B–14B) con QLoRA + `LLM2Vec` + Hard-Negative `SupCon` (Kaggle GPU):**
   - Il salto maggiore verso il 75%+: addestramento 5-fold su 2–3 backbone diversi (`Qwen`, `Gemma`, `Llama/Mistral`) con batch raggruppati per prompt e loss `CE + Hard-Negative SupCon`.
6. **Fase F — Stacking Calibrato (Livello 2) + Post-Processing (Livello 3) + Submission Offline:**
   - Temperature Scaling su ogni OOF, Meta-Learner validato in Nested GroupKFold, Specialisti Intra-Famiglia, Sinkhorn / Class Multipliers (e Hungarian con guardrail se confermato).

---

## 6. Bibliografia e Articoli di Riferimento

Tutti gli articoli seguenti sono fonti reali e direttamente applicabili agli step descritti sopra:

### Authorship Attribution & LLM Fingerprinting
1. **Sun, M., Yin, Y., Xu, Z., Kolter, J. Z., & Liu, Z. (2025).** *Idiosyncrasies in Large Language Models.* ICML 2025 — [arXiv:2502.12150](https://arxiv.org/abs/2502.12150)  
   *Riferimento centrale per lo Step 3: dimostra che i backbone basati su LLM catturano firme lessicali e semantiche uniche tra LLM frontier con accuracy >97%.*
2. **Wegmann, A., Schraagen, M., & Nguyen, D. (2022).** *Same Author or Just Same Topic? Towards Content-Independent Style Representations.* RepL4NLP @ ACL 2022 — [arXiv:2204.04907](https://arxiv.org/abs/2204.04907)  
   *Fondamento teorico dello Step 4: come impedire al modello di imparare il topic del prompt usando training contrastivo controllato per contenuto.*
3. **Rivera-Soto, R. A., Miano, O. E., Ordonez, J., Chen, B. Y., Khan, A., Bishop, M., & Andrews, N. (2021).** *Learning Universal Authorship Representations (LUAR).* EMNLP 2021 — [ACL Anthology](https://aclanthology.org/2021.emnlp-main.70/)  
   *Riferimento per embedding di stile generalizzabili zero-shot tra domini e argomenti diversi.*
4. **Li, L., Wang, P., Ren, K., Sun, T., & Qiu, X. (2023).** *Origin Tracing and Detecting of LLMs (Sniffer).* — [arXiv:2304.14072](https://arxiv.org/abs/2304.14072)  
   *Origin tracing multi-LLM tramite feature contrastive di perplexity tra modelli osservatori, funzionante anche su modelli black-box.*

### Segnali Probabilistici / Zero-Shot Surprisal (Observer LLMs)
5. **Hans, A., Schwarzschild, A., Cherepanova, V., Kazemi, H., Saha, A., Goldblum, M., Geiping, J., & Goldstein, T. (2024).** *Spotting LLMs With Binoculars: Zero-Shot Detection of Machine-Generated Text.* ICML 2024 — [arXiv:2401.12070](https://arxiv.org/abs/2401.12070)  
   *Rapporto perplexity / cross-perplexity tra coppie di modelli per eliminare la varianza legata al topic.*
6. **Bao, G., Zhao, Y., Teng, Z., Yang, L., & Zhang, Y. (2024).** *Fast-DetectGPT: Efficient Zero-Shot Detection of Machine-Generated Text via Conditional Probability Curvature.* ICLR 2024 — [arXiv:2310.05130](https://arxiv.org/abs/2310.05130)  
   *Curvatura della probabilità condizionale in un solo forward pass (340$\times$ più veloce di DetectGPT).*

### Architetture Transformer, LLM Fine-Tuning & Regolarizzazione
7. **BehnamGhader, P., Adlakha, V., Mosbach, M., Bahdanau, D., Chapados, N., & Reddy, S. (2024).** *LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders.* — [arXiv:2404.05961](https://arxiv.org/abs/2404.05961)  
   *Come abilitare attenzione bidirezionale nei decoder LLM per trasformarli in encoder potentissimi.*
8. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023 — [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)  
   *Fine-tuning di LLM 7B–14B con quantizzazione 4-bit NF4 su singole GPU Kaggle.*
9. **He, P., Gao, J., & Chen, W. (2021).** *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* — [arXiv:2111.09543](https://arxiv.org/abs/2111.09543)  
   *Encoder di riferimento con attention relativa disaccoppiata e pre-training RTD.*
10. **Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., et al. (2024).** *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference (ModernBERT).* — [arXiv:2412.13663](https://arxiv.org/abs/2412.13663)  
    *Encoder bidirezionale moderno con RoPE e vocabolario aggiornato per diversità architetturale.*
11. **Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020).** *Supervised Contrastive Learning (SupCon).* NeurIPS 2020 — [arXiv:2004.11362](https://arxiv.org/abs/2004.11362)  
    *Formulazione della loss contrastiva supervisionata adattata ai nostri hard negative intra-prompt.*
12. **Wu, D., Xia, S., & Wang, Y. (2020).** *Adversarial Weight Perturbation Helps Robust Generalization (AWP).* NeurIPS 2020 — [arXiv:2004.05884](https://arxiv.org/abs/2004.05884)  
    *Regolarizzazione della piattezza della loss per evitare overfitting su piccoli dataset.*

### Calibrazione & Post-Processing (Optimal Transport)
13. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017 — [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)  
    *Temperature Scaling per calibrare probabilità di reti neurali prima dello stacking.*
14. **Cuturi, M. (2013).** *Sinkhorn Distances: Lightspeed Computation of Optimal Transport.* NeurIPS 2013 — [arXiv:1306.0895](https://arxiv.org/abs/1306.0895)  
    *Algoritmo di Sinkhorn-Knopp per Optimal Transport entropico applicabile al bilanciamento delle predizioni per Balanced Accuracy.*
