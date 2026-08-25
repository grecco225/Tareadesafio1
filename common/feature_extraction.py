"""
Extracción de features estilométricas para detección de texto IA vs Humano.
Usado tanto en el notebook de entrenamiento (JupyterLab) como en el backend (VS Code),
para garantizar que el texto se procese EXACTAMENTE igual en ambos lados.
"""
import re
import numpy as np
from collections import Counter

FUNCTION_WORDS = [
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "a", "al",
    "en", "y", "o", "que", "es", "son", "fue", "era", "ser", "estar", "está", "están",
    "por", "para", "con", "sin", "sobre", "entre", "como", "pero", "más", "muy",
    "también", "no", "sí", "se", "su", "sus", "le", "les", "lo", "me", "te", "nos",
    "mi", "tu", "él", "ella", "ellos", "ellas", "nosotros", "ustedes", "yo", "tú",
    "esto", "eso", "esta", "este", "estos", "estas", "cual", "cuales", "quien",
    "quienes", "cuando", "donde", "porque", "pues", "así", "aunque", "si", "hay",
    "había", "han", "he", "has", "hemos", "todo", "toda", "todos", "todas", "otro",
    "otra", "otros", "otras", "cada", "algo", "nada", "alguien", "nadie", "solo",
    "sólo", "ya", "aún", "todavía", "desde", "hasta", "durante", "mientras",
]


def _sentences(text: str):
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in sents if len(s) > 0]


def _words(text: str):
    return re.findall(r"[A-Za-zÀ-ÿ']+", text)


def stylometric_features(text: str) -> dict:
    """
    Extrae features de estilo que no dependen del tema/contenido, solo de CÓMO
    está escrito el texto. Estas son las features que en el paper de StoryScope
    (y en general en la literatura de detección) más discriminan entre humano e IA.
    """
    text = text or ""
    sents = _sentences(text)
    words = _words(text)
    n_words = max(len(words), 1)
    n_sents = max(len(sents), 1)

    sent_lengths = [len(_words(s)) for s in sents] or [0]
    word_lengths = [len(w) for w in words] or [0]

    vocab = set(w.lower() for w in words)
    ttr = len(vocab) / n_words

    fw_counts = Counter(w.lower() for w in words)
    fw_freq = sum(fw_counts.get(w, 0) for w in FUNCTION_WORDS) / n_words

    em_dash = text.count("—") + text.count("–") + text.count("--")
    semicolons = text.count(";")
    colons = text.count(":")
    exclamations = text.count("!")
    questions = text.count("?")
    quotes = text.count('"') + text.count("'")
    long_words = sum(1 for w in words if len(w) >= 7) / n_words

    mean_sent_len = float(np.mean(sent_lengths))
    std_sent_len = float(np.std(sent_lengths))

    features = {
        "avg_sentence_len": mean_sent_len,
        "std_sentence_len": std_sent_len,
        "avg_word_len": float(np.mean(word_lengths)),
        "vocab_richness_ttr": float(ttr),
        "function_word_freq": float(fw_freq),
        "em_dash_per_1000w": float(em_dash / n_words * 1000),
        "semicolon_per_1000w": float(semicolons / n_words * 1000),
        "colon_per_1000w": float(colons / n_words * 1000),
        "exclamation_per_1000w": float(exclamations / n_words * 1000),
        "question_per_1000w": float(questions / n_words * 1000),
        "quote_per_1000w": float(quotes / n_words * 1000),
        "long_word_ratio": float(long_words),
        "n_words": float(n_words),
        "n_sentences": float(n_sents),
        "words_per_sentence_cv": float(std_sent_len / (mean_sent_len + 1e-6)),
    }
    return features


FEATURE_NAMES = list(
    stylometric_features(
        "Este es un texto de ejemplo solamente para nombrar las columnas de features."
    ).keys()
)