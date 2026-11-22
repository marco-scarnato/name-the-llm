"""Feature engineering stilometrico per l'attribuzione d'autore di LLM ('Name That LLM')."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np
import pandas as pd

# Pattern compilati una sola volta a livello di modulo per velocizzare l'estrazione
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
WORD_RE = re.compile(r"\b[A-Za-z0-9']+\b")
ALPHA_WORD_RE = re.compile(r"\b[A-Za-z]+\b")
CONTRACTIONS_RE = re.compile(
    r"\b(?:don't|doesn't|didn't|won't|wouldn't|can't|couldn't|shouldn't|isn't|aren't|"
    r"wasn't|weren't|haven't|hasn't|hadn't|it's|that's|there's|what's|who's|"
    r"we're|they're|you're|i'm|we've|they've|you've|we'll|they'll|you'll|"
    r"don’t|doesn’t|didn’t|won’t|wouldn’t|can’t|couldn’t|shouldn’t|isn’t|aren’t|"
    r"it’s|that’s|there’s|we’re|they’re)\b",
    re.IGNORECASE,
)

# 88 function words inglesi indipendenti dall'argomento del prompt
FUNCTION_WORDS = [
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it",
    "as", "with", "by", "on", "from", "at", "this", "or", "an", "be",
    "not", "are", "but", "its", "into", "more", "which", "their", "can", "than",
    "through", "when", "while", "where", "what", "how", "even", "both", "each",
    "between", "within", "without", "because", "though", "although", "since",
    "still", "only", "also", "just", "so", "then", "such", "most", "all", "no",
    "one", "own", "yet", "rather", "whether", "until", "before", "after", "under",
    "over", "about", "against", "across", "beyond", "often", "merely", "simply",
    "ultimately", "however", "indeed", "thus", "therefore", "perhaps", "never",
    "always", "already", "almost", "enough", "less", "far", "too", "very",
]

# Costrutti retorici, connettivi e pattern morfologici/sintattici ricorrenti negli LLM
DISCOURSE_PATTERNS = {
    "pat_not_just": re.compile(r"\bnot (?:just|only|merely|simply)\b", re.I),
    "pat_rather_than": re.compile(r"\brather than\b", re.I),
    "pat_in_essence": re.compile(r"\b(?:in essence|in short|in other words|in effect|in practice|in turn)\b", re.I),
    "pat_contrast": re.compile(r"\b(?:however|nonetheless|nevertheless|conversely|meanwhile|instead)\b", re.I),
    "pat_additive": re.compile(r"\b(?:moreover|furthermore|additionally|likewise|similarly)\b", re.I),
    "pat_causal": re.compile(r"\b(?:therefore|thus|hence|consequently|accordingly)\b", re.I),
    "pat_hedging": re.compile(r"\b(?:arguably|seemingly|apparently|perhaps|likely|potentially|roughly)\b", re.I),
    "pat_emphasis": re.compile(r"\b(?:precisely|quietly|fundamentally|inherently|profoundly|remarkably|strikingly|crucially|notably|essentially)\b", re.I),
    "pat_paradox": re.compile(r"\b(?:paradox|irony|ironically|tension|mirror|echo|shape|reshape|reveal|uncover|unfold)\b", re.I),
    "pat_it_is": re.compile(r"\bit is\b", re.I),
    "pat_there_is": re.compile(r"\bthere (?:is|are)\b", re.I),
    "pat_this_is": re.compile(r"\bthis (?:is|means|creates|reveals|leaves|makes|turns)\b", re.I),
    "pat_what_makes": re.compile(r"\bwhat (?:makes|matters|remains|emerges|follows|happens)\b", re.I),
    "pat_em_not": re.compile(r"—\s*(?:not|no|neither)\b", re.I),
    "pat_em_art": re.compile(r"—\s*(?:a|an|the)\b", re.I),
    "pat_em_conj": re.compile(r"—\s*(?:and|or|but|yet)\b", re.I),
    "pat_colon_clause": re.compile(r":\s+[a-z]"),
    "pat_colon_cap": re.compile(r":\s+[A-Z]"),
    "pat_hyphenated": re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b"),
    "pat_gerund": re.compile(r"\b[A-Za-z]{4,}ing\b"),
    "pat_ly_adverb": re.compile(r"\b[A-Za-z]{4,}ly\b"),
    "pat_tion_noun": re.compile(r"\b[A-Za-z]{4,}(?:tion|sion|ment|ness|ity)\b"),
}

# Parole iniziali di frase più frequenti per catturare lo stile di apertura dei periodi
SENT_START_WORDS = [
    "the", "in", "a", "when", "yet", "but", "this", "it", "by", "as",
    "for", "while", "what", "even", "over", "each", "that", "not", "and", "or",
]


def _char_entropy(text: str) -> float:
    """Calcola l'entropia di Shannon (in bit) sulla distribuzione dei caratteri.

    Args:
        text: Stringa di testo in ingresso.

    Returns:
        Entropia in bit/carattere; ``0.0`` se la stringa è vuota.
    """
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_stylometric_features(texts: Iterable[str]) -> pd.DataFrame:
    """Estrae 198 feature stilometriche indipendenti dall'argomento da una sequenza di testi.

    Le feature coprono 7 categorie:
        1. Lunghezza e ritmo delle frasi (media, deviazione standard, min/max, prima/ultima frase).
        2. Morfologia delle parole (lunghezza media e distribuzione per fascia di lunghezza).
        3. Ricchezza lessicale (TTR, Root-TTR, rapporto hapax, entropia caratteri).
        4. Maiuscole, cifre, caratteri non-ASCII e contrazioni.
        5. Punteggiatura e tipografia (em-dash con/senza spazi, virgolette curve vs dritte, due punti, ecc.).
        6. Tassi di pattern retorici/discorsivi e frequenza delle parole iniziali di frase.
        7. Frequenza normalizzata (per 100 parole) di 88 function words.

    Args:
        texts: Iterabile di stringhe (es. colonna ``df["text"]``).

    Returns:
        DataFrame pandas con una riga per testo e 198 colonne numeriche float.
    """
    rows = []
    for text in texts:
        n_char = max(len(text), 1)
        words = WORD_RE.findall(text)
        alpha_words = ALPHA_WORD_RE.findall(text)
        n_words = max(len(words), 1)
        n_alpha = max(len(alpha_words), 1)
        lower_words = [w.lower() for w in alpha_words]
        word_counts = Counter(lower_words)
        n_unique = len(word_counts)

        sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
        n_sents = max(len(sents), 1)
        sent_word_lens = [len(WORD_RE.findall(s)) for s in sents] or [n_words]
        sent_char_lens = [len(s) for s in sents] or [n_char]

        word_lens = [len(w) for w in alpha_words] or [0]
        avg_sent_w = float(np.mean(sent_word_lens))
        std_sent_w = float(np.std(sent_word_lens))

        # Conteggi puntuali di segni tipografici distintivi tra famiglie LLM
        em_dash = text.count("—")
        spaced_em = text.count(" — ")
        unspaced_em = em_dash - spaced_em
        en_dash = text.count("–")
        hyphen = text.count("-")
        double_hyphen = text.count("--")
        colon = text.count(":")
        semicolon = text.count(";")
        comma = text.count(",")
        period = text.count(".")
        question = text.count("?")
        exclamation = text.count("!")
        ellipsis = text.count("...") + text.count("…")
        open_paren = text.count("(")
        curly_dq = text.count("“") + text.count("”")
        curly_sq = text.count("‘") + text.count("’")
        straight_dq = text.count('"')
        straight_sq = text.count("'")
        non_ascii = sum(ord(c) > 127 for c in text)
        upper_chars = sum(c.isupper() for c in text)
        digit_chars = sum(c.isdigit() for c in text)
        punct_chars = sum(not c.isalnum() and not c.isspace() for c in text)
        title_words = sum(w[0].isupper() and w[1:].islower() for w in alpha_words if len(w) > 1)
        all_caps_words = sum(w.isupper() and len(w) > 1 for w in alpha_words)
        contractions = len(CONTRACTIONS_RE.findall(text))
        hapax = sum(1 for c in word_counts.values() if c == 1)

        # Estrae la prima parola alfabetica di ogni frase (ignorando eventuali virgolette/parentesi)
        sent_starts = []
        for s in sents:
            m = ALPHA_WORD_RE.match(s.lstrip("\"'“‘("))
            sent_starts.append(m.group(0).lower() if m else "")
        start_counts = Counter(sent_starts)

        feat = {
            # Lunghezze e ritmo dei periodi
            "char_len": float(len(text)),
            "log_char_len": math.log1p(len(text)),
            "word_count": float(len(words)),
            "sent_count": float(len(sents)),
            "avg_sent_words": avg_sent_w,
            "std_sent_words": std_sent_w,
            "cv_sent_words": std_sent_w / (avg_sent_w + 1e-6),
            "min_sent_words": float(min(sent_word_lens)),
            "max_sent_words": float(max(sent_word_lens)),
            "range_sent_words": float(max(sent_word_lens) - min(sent_word_lens)),
            "first_sent_words": float(sent_word_lens[0]),
            "last_sent_words": float(sent_word_lens[-1]),
            "last_to_avg_sent": float(sent_word_lens[-1]) / (avg_sent_w + 1e-6),
            "first_to_avg_sent": float(sent_word_lens[0]) / (avg_sent_w + 1e-6),
            "avg_sent_chars": float(np.mean(sent_char_lens)),
            # Morfologia delle parole
            "avg_word_len": float(np.mean(word_lens)),
            "std_word_len": float(np.std(word_lens)),
            "short_word_rate": sum(l <= 3 for l in word_lens) / n_alpha,
            "med_word_rate": sum(4 <= l <= 6 for l in word_lens) / n_alpha,
            "long_word_rate": sum(l >= 7 for l in word_lens) / n_alpha,
            "vlong_word_rate": sum(l >= 10 for l in word_lens) / n_alpha,
            # Ricchezza lessicale
            "ttr": n_unique / n_alpha,
            "root_ttr": n_unique / math.sqrt(n_alpha),
            "hapax_ratio": hapax / n_alpha,
            "char_entropy": _char_entropy(text),
            # Maiuscole, cifre, caratteri non-ASCII e contrazioni
            "upper_char_ratio": upper_chars / n_char,
            "digit_char_ratio": digit_chars / n_char,
            "punct_char_ratio": punct_chars / n_char,
            "non_ascii_count": float(non_ascii),
            "non_ascii_rate": non_ascii / n_char,
            "title_word_rate": title_words / n_alpha,
            "all_caps_rate": all_caps_words / n_alpha,
            "contractions_count": float(contractions),
            "contractions_per_100w": 100.0 * contractions / n_words,
            # Conteggi e tassi di punteggiatura e virgolette
            "em_dash_count": float(em_dash),
            "em_dash_per_100w": 100.0 * em_dash / n_words,
            "em_dash_per_sent": em_dash / n_sents,
            "has_em_dash": float(em_dash > 0),
            "spaced_em_count": float(spaced_em),
            "unspaced_em_count": float(unspaced_em),
            "spaced_em_ratio": spaced_em / (em_dash + 1e-6),
            "en_dash_count": float(en_dash),
            "hyphen_count": float(hyphen),
            "hyphen_per_100w": 100.0 * hyphen / n_words,
            "double_hyphen_count": float(double_hyphen),
            "colon_count": float(colon),
            "colon_per_100w": 100.0 * colon / n_words,
            "colon_per_sent": colon / n_sents,
            "has_colon": float(colon > 0),
            "semicolon_count": float(semicolon),
            "semicolon_per_100w": 100.0 * semicolon / n_words,
            "semicolon_per_sent": semicolon / n_sents,
            "comma_count": float(comma),
            "comma_per_100w": 100.0 * comma / n_words,
            "comma_per_sent": comma / n_sents,
            "period_per_100w": 100.0 * period / n_words,
            "question_count": float(question),
            "exclamation_count": float(exclamation),
            "ellipsis_count": float(ellipsis),
            "open_paren_count": float(open_paren),
            "open_paren_per_100w": 100.0 * open_paren / n_words,
            "curly_dq_count": float(curly_dq),
            "curly_sq_count": float(curly_sq),
            "straight_dq_count": float(straight_dq),
            "straight_sq_count": float(straight_sq),
            "has_curly_quotes": float((curly_dq + curly_sq) > 0),
            "has_straight_quotes": float((straight_dq + straight_sq) > 0),
            "conj_sent_start_rate": sum(
                start_counts[w] for w in ("but", "yet", "and", "so", "or")
            ) / n_sents,
        }

        # Tasso ogni 100 parole dei pattern retorici/discorsivi
        for name, pat in DISCOURSE_PATTERNS.items():
            cnt = len(pat.findall(text))
            feat[f"{name}_rate"] = 100.0 * cnt / n_words

        # Frequenza normalizzata sul numero di frasi per le parole di apertura
        for sw in SENT_START_WORDS:
            feat[f"sstart_{sw}"] = start_counts[sw] / n_sents

        # Frequenza per 100 parole alfabetiche delle function words
        for fw in FUNCTION_WORDS:
            feat[f"fw_{fw}"] = 100.0 * word_counts[fw] / n_alpha

        rows.append(feat)

    return pd.DataFrame(rows)
