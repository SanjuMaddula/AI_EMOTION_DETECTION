"""
Emotion-Aware Learning Support Engine — Streamlit UI
Single-file build: preprocessing, model definitions, prediction engine,
and the Google-Drive model downloader are all inlined below (originally
split across src/preprocessing.py, src/model.py, src/bert_model.py,
src/predict.py and download_models.py), so this one file is all you need
alongside the models/ folder.

Run:  streamlit run app.py
"""

from __future__ import annotations

import csv
import json
import logging
import os
import pickle
import re
import string
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent


# ══════════════════════════════════════════════════════════════════════════
# MODULE: preprocessing  (originally src/preprocessing.py)
# ──────────────────────────────────────────────────────────────────────────
# Text preprocessing for emotion detection.
# - validate_input()        : length / empty guard
# - clean_text()             : lowercase, URL/mention/HTML strip
# - tokenize_and_lemmatize() : NLTK tokenise → stopword filter → lemmatise
# - preprocess_for_bilstm()  : cleaned + lemmatised string for Keras tokeniser
# - preprocess_for_bert()    : lightly cleaned string for DistilBERT tokeniser
# - full_preprocess()        : convenience wrapper returning both variants
# ══════════════════════════════════════════════════════════════════════════

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ── NLTK data bootstrap ────────────────────────────────────────────────────
for _pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(
            f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}"
        )
    except LookupError:
        nltk.download(_pkg, quiet=True)

_LEMMATIZER = WordNetLemmatizer()
_STOPWORDS = set(stopwords.words("english"))
# Keep negations — they carry strong sentiment signal
_KEEP_WORDS = {"no", "not", "never", "nor", "neither", "hardly", "barely"}
_STOPWORDS -= _KEEP_WORDS

MAX_INPUT_CHARS = 2000

# ── Emotion classes (single source of truth used across the whole project) ─
EMOTION_CLASSES: List[str] = [
    "Confused", "Frustrated", "Curious",
    "Confident", "Excited", "Anxious", "Neutral",
]
NUM_CLASSES = len(EMOTION_CLASSES)
LABEL2IDX = {e: i for i, e in enumerate(EMOTION_CLASSES)}
IDX2LABEL = {i: e for i, e in enumerate(EMOTION_CLASSES)}

# ── Mixed-emotion threshold ────────────────────────────────────────────────
MIXED_EMOTION_THRESHOLD = 0.15


def validate_input(text: str) -> Tuple[bool, str]:
    """Return (is_valid, error_message)."""
    stripped = text.strip()
    if not stripped:
        return False, "Please enter some text before analysing."
    if len(stripped) > MAX_INPUT_CHARS:
        return False, (
            f"Input is too long ({len(stripped)} chars). "
            f"Please keep it under {MAX_INPUT_CHARS} characters."
        )
    return True, ""


def clean_text(text: str) -> str:
    """Lowercase + strip URLs, @mentions, HTML tags, extra whitespace."""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(text: str) -> List[str]:
    """Tokenise → remove stopwords (keep negations) → lemmatise."""
    tokens = word_tokenize(text)
    return [
        _LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in string.punctuation
        and (t not in _STOPWORDS or t in _KEEP_WORDS)
    ]


def preprocess_for_bilstm(text: str) -> str:
    """
    Full pipeline for BiLSTM: clean → tokenise → lemmatise → join.
    Returns a single string ready for Keras Tokenizer.texts_to_sequences().
    """
    return " ".join(tokenize_and_lemmatize(clean_text(text)))


def preprocess_for_bert(text: str) -> str:
    """
    Light cleaning for DistilBERT.
    The HuggingFace tokeniser handles sub-word splitting; we just normalise.
    """
    return clean_text(text)


def full_preprocess(text: str) -> dict:
    """
    Returns dict with:
      original      : stripped raw text
      bilstm_input  : cleaned + lemmatised string
      bert_input    : lightly cleaned string
    """
    stripped = text.strip()
    return {
        "original": stripped,
        "bilstm_input": preprocess_for_bilstm(stripped),
        "bert_input": preprocess_for_bert(stripped),
    }


# ══════════════════════════════════════════════════════════════════════════
# MODULE: model  (originally src/model.py)
# ──────────────────────────────────────────────────────────────────────────
# BiLSTM model definition (TensorFlow / Keras).
#   Embedding(vocab_size, 128, input_length=50)
#   → Bidirectional LSTM(64, return_sequences=True)
#   → Bidirectional LSTM(32)
#   → Dense(64, relu) → Dropout(0.3) → Dense(7, softmax)
# Also defines the GoEmotions-28 → 7-class label mapping used by train.py.
# ══════════════════════════════════════════════════════════════════════════

# ── GoEmotions 28-label → 7-class mapping ─────────────────────────────────
GOEMOTIONS_MAP: dict[str, str] = {
    # Confused
    "confusion":      "Confused",
    "realization":    "Confused",
    # Frustrated
    "anger":          "Frustrated",
    "annoyance":      "Frustrated",
    "disappointment": "Frustrated",
    "disapproval":    "Frustrated",
    # Curious
    "curiosity":      "Curious",
    "surprise":       "Curious",
    # Confident
    "approval":       "Confident",
    "admiration":     "Confident",
    "pride":          "Confident",
    # Excited
    "excitement":     "Excited",
    "joy":            "Excited",
    "amusement":      "Excited",
    "optimism":       "Excited",
    "love":           "Excited",
    "desire":         "Excited",
    # Anxious
    "fear":           "Anxious",
    "nervousness":    "Anxious",
    "embarrassment":  "Anxious",
    "caring":         "Anxious",
    # Neutral
    "neutral":        "Neutral",
    "relief":         "Neutral",
    "gratitude":      "Neutral",
    "sadness":        "Neutral",
    "grief":          "Neutral",
    "remorse":        "Neutral",
    "disgust":        "Neutral",
}

# ── BiLSTM hyperparameters ──────────────────────────────────────────────────
VOCAB_SIZE = 10_000
EMBED_DIM = 128
MAX_LEN = 50
BILSTM_MAX_LEN = MAX_LEN


def build_bilstm(
    vocab_size: int = VOCAB_SIZE,
    embed_dim: int = EMBED_DIM,
    max_len: int = MAX_LEN,
    num_classes: int = NUM_CLASSES,
):
    """
    Build and compile the BiLSTM Keras model.
    Requires TensorFlow to be installed.
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required to build the BiLSTM model. "
            "Install it with: pip install tensorflow"
        ) from exc

    model = keras.Sequential(
        [
            layers.Embedding(vocab_size, embed_dim, input_length=max_len),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.Bidirectional(layers.LSTM(32)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="bilstm_emotion",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ══════════════════════════════════════════════════════════════════════════
# MODULE: bert_model  (originally src/bert_model.py)
# ──────────────────────────────────────────────────────────────────────────
# DistilBERT model definition and dataset helper (PyTorch / HuggingFace).
# ══════════════════════════════════════════════════════════════════════════

BERT_BASE = "distilbert-base-uncased"
BERT_MAX_LEN = 64
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5


def get_tokenizer():
    """Return the DistilBERT fast tokeniser (downloads on first call)."""
    try:
        from transformers import DistilBertTokenizerFast
    except ImportError as exc:
        raise ImportError(
            "transformers is required. Install with: pip install transformers"
        ) from exc
    return DistilBertTokenizerFast.from_pretrained(BERT_BASE)


def build_bert_model(num_labels: int = NUM_CLASSES):
    """
    Load distilbert-base-uncased with a fresh 7-class classification head.
    Sets id2label / label2id so save_pretrained() stores the mapping.
    """
    try:
        from transformers import DistilBertForSequenceClassification
    except ImportError as exc:
        raise ImportError(
            "transformers is required. Install with: pip install transformers"
        ) from exc

    return DistilBertForSequenceClassification.from_pretrained(
        BERT_BASE,
        num_labels=num_labels,
        id2label=IDX2LABEL,
        label2id=LABEL2IDX,
        ignore_mismatched_sizes=True,
    )


class EmotionDataset:
    """
    torch.utils.data.Dataset wrapping pre-tokenised inputs and integer labels.
    """

    def __init__(self, texts, labels, tokenizer, max_length: int = BERT_MAX_LEN):
        try:
            import torch
            from torch.utils.data import Dataset  # noqa: F401 – keep for isinstance checks
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required. Install with: pip install torch"
            ) from exc

        self._torch = torch
        self.labels = labels

        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self._torch.tensor(self.labels[idx], dtype=self._torch.long)
        return item


# ══════════════════════════════════════════════════════════════════════════
# MODULE: download_models  (originally download_models.py)
# ──────────────────────────────────────────────────────────────────────────
# Downloads trained model files from Google Drive at startup.
# Uses gdown with fuzzy=True to handle Google's virus-scan redirect for
# large files.
# ══════════════════════════════════════════════════════════════════════════

_DL_BILSTM_DIR = Path("models/bilstm")
_DL_BERT_DIR = Path("models/bert_emotion_model_final")

# Google Drive file IDs
_FILE_MAP = {
    "GDRIVE_BILSTM_NPZ":   (_DL_BILSTM_DIR / "bilstm_weights.npz", "1O0xVTuOlMeluoYb2IkUxz2mcjPJAO_85"),
    "GDRIVE_BILSTM_TOK":   (_DL_BILSTM_DIR / "tokenizer.json",     "1LJSDzf1wd8HYGpnheR5cMmssb0V1ZaE4"),
    "GDRIVE_BERT_WEIGHTS": (_DL_BERT_DIR / "model.safetensors",    "1JmDVeow6zQ4d4vpwErAvk7zpnTjIkizq"),
}


def _download_file(file_id: str, dest: Path) -> bool:
    """Download from Google Drive with multiple fallback methods."""
    if dest.exists() and dest.stat().st_size > 1000:
        log.info("Already exists: %s", dest.name)
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)

    # Method 1: gdown (without fuzzy for compatibility with older versions)
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}&export=download"
        log.info("Downloading %s via gdown...", dest.name)
        gdown.download(url, str(dest), quiet=False)
        if dest.exists() and dest.stat().st_size > 1000:
            log.info("Downloaded %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
            return True
        log.warning("gdown produced empty file for %s, trying fallback...", dest.name)
    except Exception as e:
        log.warning("gdown failed for %s: %s", dest.name, e)

    # Method 2: requests with session (handles cookies for large files)
    try:
        import requests
        log.info("Downloading %s via requests...", dest.name)
        session = requests.Session()
        url = f"https://drive.google.com/uc?export=download&id={file_id}"
        response = session.get(url, stream=True, timeout=300)

        # Handle Google's virus-scan confirmation for large files
        token = None
        for key, value in response.cookies.items():
            if key.startswith("download_warning"):
                token = value
                break

        if token:
            url = f"https://drive.google.com/uc?export=download&confirm={token}&id={file_id}"
            response = session.get(url, stream=True, timeout=300)

        with open(dest, "wb") as f:
            for chunk in response.iter_content(chunk_size=32768):
                if chunk:
                    f.write(chunk)

        if dest.exists() and dest.stat().st_size > 1000:
            log.info("Downloaded %s via requests (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
            return True
    except Exception as e:
        log.warning("requests fallback failed for %s: %s", dest.name, e)

    log.error("All download methods failed for %s", dest.name)
    return False


def ensure_models() -> tuple[bool, str]:
    """
    Download all model files if not present.
    Returns (success, error_message).
    """
    all_present = all(
        path.exists() and path.stat().st_size > 1000
        for path, _ in _FILE_MAP.values()
    )
    if all_present:
        log.info("All model files already present.")
        return True, ""

    log.info("Downloading missing model files from Google Drive...")

    for env_var, (dest, default_id) in _FILE_MAP.items():
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        file_id = os.getenv(env_var, default_id)
        if not _download_file(file_id, dest):
            return False, (
                f"Failed to download {dest.name}. "
                "Make sure the Google Drive file is shared as 'Anyone with the link can view'."
            )

    log.info("All model files ready.")
    return True, ""


# ── Download models from Google Drive if running on cloud ─────────────────
try:
    _dl_ok, _dl_err = ensure_models()
    if not _dl_ok and _dl_err:
        logging.warning("Model download: %s", _dl_err)
except Exception:
    pass  # Local run — models already on disk


# ══════════════════════════════════════════════════════════════════════════
# MODULE: predict  (originally src/predict.py)
# ──────────────────────────────────────────────────────────────────────────
# Unified real-model inference engine for the Emotion-Aware Learning
# Support Engine.
#
# NO stub mode.  If model files are missing, ModelNotReadyError is raised
# with a clear message telling the user to run training first.
#
# Prediction result schema
# ------------------------
# {
#     "ok":                 bool,
#     "error":              str | None,
#     "input_text":         str,
#     "bilstm": {
#         "primary":            str,
#         "primary_confidence": float,
#         "is_mixed":           bool,
#         "secondary":          str | None,
#         "secondary_confidence": float | None,
#         "all_scores":         dict[str, float],
#     },
#     "bert":   { ...same shape... },
#     "final":  { ...same shape... },
# }
# ══════════════════════════════════════════════════════════════════════════


class JsonTokenizer:
    """
    Minimal tokenizer loaded from a plain JSON file.
    Replicates Keras Tokenizer.texts_to_sequences() with no framework imports.
    """
    def __init__(self, json_path: str):
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        self._word_index = data["word_index"]
        self._oov = data.get("oov_token", "<OOV>")
        self._oov_id = self._word_index.get(self._oov, 1)
        self._num_words = data.get("num_words", 10000)

    def texts_to_sequences(self, texts):
        result = []
        for text in texts:
            seq = []
            for word in str(text).lower().split():
                idx = self._word_index.get(word, self._oov_id)
                if idx < self._num_words:
                    seq.append(idx)
                else:
                    seq.append(self._oov_id)
            result.append(seq)
        return result


# ── Resolved model paths ───────────────────────────────────────────────────
BILSTM_NPZ = _ROOT / "models" / "bilstm" / "bilstm_weights.npz"
BILSTM_TOK_JSON = _ROOT / "models" / "bilstm" / "tokenizer.json"
BILSTM_TOK_PKL = _ROOT / "models" / "bilstm" / "tokenizer.pkl"   # legacy fallback
BERT_DIR = _ROOT / "models" / "bert_emotion_model_final"


class ModelNotReadyError(RuntimeError):
    """
    Raised when a required model file or directory is missing.
    The message contains actionable instructions for the user.
    """


def _require_tensorflow():
    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        return tf, pad_sequences
    except ImportError:
        raise ModelNotReadyError(
            "TensorFlow is not installed. "
            "Run:  pip install tensorflow"
        )


def _require_torch():
    try:
        import torch
        from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
        return torch, DistilBertTokenizerFast, DistilBertForSequenceClassification
    except ImportError:
        raise ModelNotReadyError(
            "PyTorch or transformers is not installed. "
            "Run:  pip install torch transformers"
        )


def _load_bilstm():
    """
    Rebuild BiLSTM from build_bilstm() and load weights from a numpy .npz file.
    Fully TF/Keras version independent — no config serialization used.
    """
    tf, pad_sequences = _require_tensorflow()

    if not BILSTM_NPZ.exists():
        raise ModelNotReadyError(
            f"BiLSTM weights not found at:\n  {BILSTM_NPZ}\n\n"
            "Train it first with:\n"
            "  python src/train.py --model bilstm"
        )
    if not BILSTM_TOK_JSON.exists() and not BILSTM_TOK_PKL.exists():
        raise ModelNotReadyError(
            f"BiLSTM tokenizer not found.\n"
            "Re-run training:  python src/train.py --model bilstm"
        )

    log.info("Building BiLSTM and loading weights from %s …", BILSTM_NPZ)
    model = build_bilstm(vocab_size=VOCAB_SIZE, num_classes=NUM_CLASSES)
    dummy = np.zeros((1, MAX_LEN), dtype=np.int32)
    _ = model(dummy)  # build layers

    npz = np.load(str(BILSTM_NPZ))
    weights = [npz[f"arr_{i}"] for i in range(len(npz.files))]
    model.set_weights(weights)

    # Load tokenizer — prefer JSON (no Keras dependency), fall back to pkl
    if BILSTM_TOK_JSON.exists():
        log.info("Loading tokenizer from JSON...")
        tokenizer = JsonTokenizer(str(BILSTM_TOK_JSON))
    elif BILSTM_TOK_PKL.exists():
        log.info("Loading tokenizer from pkl...")
        with open(BILSTM_TOK_PKL, "rb") as f:
            tokenizer = pickle.load(f)
    else:
        raise ModelNotReadyError(
            f"BiLSTM tokenizer not found.\n"
            "Re-run training:  python src/train.py --model bilstm"
        )
    log.info("BiLSTM loaded.")
    return model, tokenizer, pad_sequences


def _load_bert():
    """Load DistilBERT model and tokeniser. Raises ModelNotReadyError if missing."""
    torch, TokenizerFast, ModelClass = _require_torch()

    config_file = BERT_DIR / "config.json"
    if not config_file.exists():
        raise ModelNotReadyError(
            f"DistilBERT model not found at:\n  {BERT_DIR}\n\n"
            "Train it first with:\n"
            "  python src/train.py --model bert"
        )

    log.info("Loading DistilBERT from %s …", BERT_DIR)
    tokenizer = TokenizerFast.from_pretrained(str(BERT_DIR))
    model = ModelClass.from_pretrained(str(BERT_DIR))
    model.eval()
    log.info("DistilBERT loaded.")
    return model, tokenizer, torch


def _scores_to_result(scores: np.ndarray) -> dict:
    """Convert a softmax probability vector to the canonical result dict."""
    idx = np.argsort(scores)[::-1]
    pri_idx = int(idx[0])
    sec_idx = int(idx[1])
    sec_conf = float(scores[sec_idx])
    is_mixed = sec_conf >= MIXED_EMOTION_THRESHOLD

    return {
        "primary": EMOTION_CLASSES[pri_idx],
        "primary_confidence": float(scores[pri_idx]),
        "is_mixed": is_mixed,
        "secondary": EMOTION_CLASSES[sec_idx] if is_mixed else None,
        "secondary_confidence": sec_conf if is_mixed else None,
        "all_scores": {
            EMOTION_CLASSES[i]: float(scores[i]) for i in range(NUM_CLASSES)
        },
    }


def _compute_final(bert: dict, bilstm: dict) -> dict:
    """
    DistilBERT is the primary model.
    When the top-two BERT probabilities are within 2pp, blend 50/50 with BiLSTM.
    """
    b = np.array([bert["all_scores"][e] for e in EMOTION_CLASSES])
    l = np.array([bilstm["all_scores"][e] for e in EMOTION_CLASSES])

    sorted_b = np.argsort(b)[::-1]
    gap = b[sorted_b[0]] - b[sorted_b[1]]

    if gap < 0.02:
        blended = (b + l) / 2.0
        blended /= blended.sum()
        scores = blended
    else:
        scores = b

    return _scores_to_result(scores)


class EmotionPredictor:
    """
    Loads both trained classifiers at construction time.

    Raises ModelNotReadyError immediately if any model file is missing,
    so the Streamlit app can catch it and display setup instructions.

    Cache with st.cache_resource so models load once per session.
    """

    def __init__(self):
        # BiLSTM
        self._bilstm_model, self._bilstm_tok, self._pad = _load_bilstm()

        # DistilBERT
        self._bert_model, self._bert_tok, self._torch = _load_bert()

        # Move BERT to GPU if available
        self._device = "cpu"
        if self._torch.cuda.is_available():
            self._device = "cuda"
            self._bert_model.to(self._device)
            log.info("DistilBERT moved to CUDA.")

    # ── Public ─────────────────────────────────────────────────────────────

    def predict(self, text: str) -> dict:
        """
        Run full inference on a single text string.

        Returns the canonical result dict described in the module docstring.
        Returns {"ok": False, "error": <message>} on validation failure.
        On unexpected inference errors, re-raises rather than silently failing.
        """
        valid, err = validate_input(text)
        if not valid:
            return {"ok": False, "error": err}

        pp = full_preprocess(text)

        bilstm_result = self._run_bilstm(pp["bilstm_input"])
        bert_result = self._run_bert(pp["bert_input"])
        final = _compute_final(bert_result, bilstm_result)

        return {
            "ok": True,
            "error": None,
            "input_text": text.strip(),
            "bilstm": bilstm_result,
            "bert": bert_result,
            "final": final,
        }

    # ── Internal inference ─────────────────────────────────────────────────

    def _run_bilstm(self, bilstm_input: str) -> dict:
        seq = self._bilstm_tok.texts_to_sequences([bilstm_input])
        padded = self._pad(
            seq, maxlen=BILSTM_MAX_LEN, padding="post", truncating="post"
        )
        probs = self._bilstm_model.predict(padded, verbose=0)[0]
        return _scores_to_result(probs)

    def _run_bert(self, bert_input: str) -> dict:
        enc = self._bert_tok(
            bert_input,
            return_tensors="pt",
            max_length=BERT_MAX_LEN,
            truncation=True,
            padding="max_length",
        )
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with self._torch.no_grad():
            logits = self._bert_model(**enc).logits.squeeze(0)
            probs = self._torch.softmax(logits, dim=-1).cpu().numpy()
        return _scores_to_result(probs)


# ══════════════════════════════════════════════════════════════════════════
# STREAMLIT APP  (originally app.py from this point on)
# ══════════════════════════════════════════════════════════════════════════


# ── Constants ──────────────────────────────────────────────────────────────
SUBJECT_OPTIONS = [
    "General / Other", "Mathematics", "Physics", "Chemistry",
    "Biology", "Computer Science", "History", "Literature",
    "Economics", "Psychology",
]
LOG_FILE = Path("data") / "interactions.csv"
LOG_FIELDS = [
    "timestamp", "input_text", "role", "subject",
    "bilstm_primary", "bilstm_conf", "bilstm_mixed", "bilstm_secondary",
    "bert_primary",   "bert_conf",   "bert_mixed",   "bert_secondary",
    "final_primary",  "final_conf",  "final_mixed",  "final_secondary",
    "gemini_response",
]
EMOTION_COLORS = {
    "Confused":   "#A855F7", "Frustrated": "#F43F5E", "Curious":   "#22D3EE",
    "Confident":  "#10B981", "Excited":    "#EC4899", "Anxious":   "#FB923C",
    "Neutral":    "#FACC15",
}
EMOTION_EMOJI = {
    "Confused": "😕", "Frustrated": "😤", "Curious":    "🤔",
    "Confident": "😎", "Excited":   "🤩", "Anxious":   "😰",
    "Neutral":   "😐",
}

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion-Aware Learning Support",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700;800&family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-0: #08060D;
    --surface: rgba(255,255,255,0.05);
    --surface-hi: rgba(255,255,255,0.09);
    --border: rgba(255,255,255,0.11);
    --border-hi: rgba(255,255,255,0.22);
    --text-hi: #FAFAFF;
    --text-mid: #C2BFE0;
    --text-lo: #8B87B0;
    --purple: #A855F7;
    --pink:   #EC4899;
    --orange: #FB923C;
    --good: #10B981;
}

* { scrollbar-width: thin; scrollbar-color: rgba(168,85,247,.45) transparent; }
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg, var(--purple), var(--pink)); border-radius: 999px; }
::-webkit-scrollbar-track { background: transparent; }

html, body, .stApp, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }

/* ---- animated ambient background ------------------------------------- */
html, body, .stApp {
    background: var(--bg-0);
    color: var(--text-hi);
    position: relative;
}
.stApp::before {
    content: "";
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
        radial-gradient(1100px 700px at 8% -8%,  rgba(168,85,247,.24) 0%, transparent 55%),
        radial-gradient(1000px 700px at 95% 4%,  rgba(236,72,153,.18) 0%, transparent 50%),
        radial-gradient(900px 650px at 45% 108%, rgba(251,146,60,.15) 0%, transparent 55%),
        radial-gradient(700px 500px at 100% 90%, rgba(16,185,129,.08) 0%, transparent 50%);
    animation: ambientDrift 22s ease-in-out infinite alternate;
}
@keyframes ambientDrift {
    0%   { transform: translate(0,0) scale(1); }
    100% { transform: translate(-1.5%, 1.5%) scale(1.04); }
}
.main .block-container { position: relative; z-index: 1; animation: pageIn .6s cubic-bezier(.22,1,.36,1) both; }
@keyframes pageIn {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ---- typography -------------------------------------------------------*/
.eyebrow {
    display:inline-flex; align-items:center; gap:.45rem;
    font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase;
    color: var(--pink); margin-bottom:.5rem; font-family:'Inter',sans-serif;
}
.eyebrow::before { content:""; width:8px; height:8px; border-radius:50%;
    background: linear-gradient(90deg, var(--purple), var(--orange));
    box-shadow: 0 0 12px rgba(236,72,153,.7);
    animation: pulseDot 2s ease-in-out infinite; }
@keyframes pulseDot {
    0%,100% { transform: scale(1); opacity:1; }
    50%     { transform: scale(1.35); opacity:.6; }
}
.title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.9rem; font-weight: 800; letter-spacing:-.03em; line-height:1.08;
    background: linear-gradient(100deg, var(--purple) 0%, var(--pink) 45%, var(--orange) 100%);
    background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text; color: transparent;
    margin: 0; animation: sheen 6s linear infinite;
}
@keyframes sheen {
    0%   { background-position: 0% center; }
    100% { background-position: 200% center; }
}
.subtitle { color: var(--text-mid); margin: .6rem 0 1.4rem 0; font-size: 1.04rem; }

.section-head { display:flex; align-items:center; gap:.7rem; margin: .4rem 0 1rem 0; }
.section-head .icon-badge {
    display:inline-flex; align-items:center; justify-content:center;
    width: 2.1rem; height: 2.1rem; border-radius: 11px; font-size: 1.05rem;
    background: var(--surface); border: 1px solid var(--border-hi);
    box-shadow: 0 4px 14px rgba(0,0,0,.35), inset 0 0 0 1px rgba(255,255,255,.03);
    transition: transform .2s ease;
}
.section-head:hover .icon-badge { transform: rotate(-6deg) scale(1.08); }
.section-head span.label {
    font-family:'Space Grotesk', sans-serif;
    font-size:1.18rem; font-weight:700; letter-spacing:-.01em;
    -webkit-background-clip: text; background-clip: text; color: transparent;
}

/* ---- pills / badges ---------------------------------------------------*/
.pill-row { display:flex; gap:.6rem; flex-wrap:wrap; margin: .3rem 0 .2rem 0; }
.pill {
    display:inline-flex; align-items:center; gap:.45rem;
    background: var(--surface); border:1px solid var(--border);
    border-radius: 999px; padding: .38rem .9rem; font-size:.8rem;
    font-weight:700; color: var(--text-mid); backdrop-filter: blur(8px);
    transition: border-color .18s ease, transform .18s ease, background .18s ease;
}
.pill:hover { border-color: var(--border-hi); transform: translateY(-1px); background: var(--surface-hi); }
.pill .dot { width:.55rem; height:.55rem; border-radius:50%; display:inline-block; }
.dot-on   { background: var(--good); box-shadow: 0 0 9px var(--good); animation: pulseDot 2.2s ease-in-out infinite; }
.dot-off  { background: #5C5878; }

.badge    { display:inline-block; border-radius:999px; padding:3px 11px;
            font-size:.74rem; font-weight:700; margin-left:4px; transition: transform .15s ease; }
.badge:hover { transform: scale(1.05); }
.badge-ok    { background:rgba(16,185,129,.18); color:#34D399; border:1px solid rgba(16,185,129,.4); }
.badge-mixed { background:rgba(236,72,153,.18); color:#F9A8D4; border:1px solid rgba(236,72,153,.4); }

/* ---- cards -------------------------------------------------------------*/
.card {
    position:relative; background: var(--surface); border:1px solid var(--border);
    border-radius: 20px; padding: 1.4rem 1.6rem 1.4rem 1.7rem; margin-bottom: 1rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 28px rgba(0,0,0,.35);
    transition: transform .22s cubic-bezier(.22,1,.36,1), border-color .22s ease, box-shadow .22s ease;
    overflow:hidden;
    animation: cardIn .5s cubic-bezier(.22,1,.36,1) both;
}
@keyframes cardIn {
    from { opacity: 0; transform: translateY(14px) scale(.98); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}
.card::before {
    content:""; position:absolute; left:0; top:0; bottom:0; width:4px;
    background: linear-gradient(180deg, var(--purple), var(--pink));
}
.card:hover {
    transform: translateY(-4px);
    border-color: rgba(255,255,255,.22);
    box-shadow: 0 18px 38px rgba(0,0,0,.45), 0 0 0 1px rgba(255,255,255,.05);
}
.card-title { font-weight:800; color: var(--text-mid); font-size:.82rem;
              text-transform:uppercase; letter-spacing:.09em; margin-bottom:.5rem; }
.emotion-line { font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:700; }
.conf-line { color: var(--text-lo); font-size:.85rem; margin-top:.3rem; }

/* animated confidence meter */
.meter-track {
    position: relative; width:100%; height:8px; border-radius:999px; margin-top:.6rem;
    background: rgba(255,255,255,.07); overflow:hidden;
    border: 1px solid rgba(255,255,255,.06);
}
.meter-fill {
    position:absolute; left:0; top:0; bottom:0; border-radius:999px;
    width: var(--pct, 0%);
    background: linear-gradient(90deg, var(--purple), var(--pink), var(--orange));
    box-shadow: 0 0 10px rgba(236,72,153,.5);
    animation: fillMeter 1.1s cubic-bezier(.22,1,.36,1) both;
}
@keyframes fillMeter {
    from { width: 0%; }
    to   { width: var(--pct, 0%); }
}

.final-card {
    position:relative; overflow:hidden;
    background: linear-gradient(135deg, rgba(168,85,247,.16), rgba(236,72,153,.11) 50%, rgba(251,146,60,.09));
    border-radius: 22px; padding: 1.8rem 2rem; margin: .6rem 0 1.2rem 0;
    backdrop-filter: blur(12px); box-shadow: 0 16px 38px rgba(0,0,0,.42);
    animation: cardIn .55s cubic-bezier(.22,1,.36,1) both, glowPulse 3.5s ease-in-out infinite;
}
@keyframes glowPulse {
    0%,100% { box-shadow: 0 16px 38px rgba(0,0,0,.42), 0 0 0 0 rgba(236,72,153,0); }
    50%     { box-shadow: 0 16px 38px rgba(0,0,0,.42), 0 0 32px 2px rgba(236,72,153,.18); }
}

.guidance-box {
    position:relative; background: var(--surface); border:1px solid var(--border);
    border-radius: 18px; padding: 1.6rem 1.8rem 1.6rem 2rem; margin-top:.8rem;
    line-height: 1.7; color: var(--text-hi);
    box-shadow: 0 10px 28px rgba(0,0,0,.32); overflow:hidden;
    animation: cardIn .5s cubic-bezier(.22,1,.36,1) both;
}
.guidance-box::before {
    content:""; position:absolute; left:0; top:0; bottom:0; width:4px;
    background: linear-gradient(180deg, var(--orange), var(--pink));
}

.setup-box {
    background: var(--surface); border: 1px solid rgba(251,146,60,.45);
    border-radius: 22px; padding: 1.9rem 2.2rem; backdrop-filter: blur(12px);
    box-shadow: 0 14px 32px rgba(0,0,0,.35);
}

/* ---- streamlit control overrides ---------------------------------------*/
.stTextArea textarea {
    background: var(--surface) !important; border:1px solid var(--border) !important;
    border-radius: 16px !important; color: var(--text-hi) !important;
    transition: border-color .18s ease, box-shadow .18s ease, background .18s ease !important;
    font-size: .98rem !important;
}
.stTextArea textarea:hover { background: var(--surface-hi) !important; }
.stTextArea textarea:focus {
    border-color: var(--pink) !important;
    box-shadow: 0 0 0 4px rgba(236,72,153,.18) !important;
}
div[data-baseweb="select"] > div {
    background: var(--surface) !important; border-radius: 14px !important;
    border-color: var(--border) !important;
    transition: border-color .18s ease, background .18s ease !important;
}
div[data-baseweb="select"] > div:hover {
    border-color: var(--border-hi) !important; background: var(--surface-hi) !important;
}

.stButton > button {
    border-radius: 14px !important; font-weight: 800 !important;
    border: 1px solid var(--border) !important;
    position: relative !important; overflow: hidden !important;
    transition: transform .15s cubic-bezier(.22,1,.36,1), box-shadow .2s ease, border-color .2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) scale(1.01);
    border-color: var(--pink) !important;
    box-shadow: 0 8px 22px rgba(236,72,153,.28);
}
.stButton > button:active { transform: translateY(0) scale(.99); }
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, var(--purple), var(--pink), var(--orange)) !important;
    background-size: 220% 100% !important;
    border: none !important; color: #0A0710 !important;
    transition: background-position .5s ease, transform .15s cubic-bezier(.22,1,.36,1), box-shadow .2s ease !important;
    box-shadow: 0 6px 20px rgba(168,85,247,.25) !important;
}
.stButton > button[kind="primary"]:hover {
    background-position: 100% 0 !important;
    box-shadow: 0 10px 26px rgba(236,72,153,.4) !important;
}

div[data-testid="stMetric"] {
    position:relative; overflow:hidden;
    background: var(--surface); border:1px solid var(--border);
    border-radius: 18px; padding: 1.1rem 1.2rem .9rem 1.4rem;
    backdrop-filter: blur(10px);
    transition: transform .2s cubic-bezier(.22,1,.36,1), border-color .2s ease;
    animation: cardIn .5s cubic-bezier(.22,1,.36,1) both;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: var(--border-hi);
}
div[data-testid="stMetric"]::before {
    content:""; position:absolute; left:0; top:0; bottom:0; width:4px;
    background: linear-gradient(180deg, var(--purple), var(--orange));
}
div[data-testid="stMetricLabel"] { color: var(--text-mid); font-weight:600; }
div[data-testid="stMetricValue"] {
    font-family:'Space Grotesk',sans-serif;
    background: linear-gradient(90deg, var(--text-hi), var(--pink));
    -webkit-background-clip: text; background-clip: text; color: transparent;
}

hr { border-color: var(--border) !important; opacity: .6; margin: 1.7rem 0 !important; }

.stTabs [data-baseweb="tab-list"] { gap: .4rem; }
.stTabs [data-baseweb="tab"] {
    color: var(--text-mid); font-weight:700; font-size:1rem;
    transition: color .18s ease, transform .18s ease;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--text-hi); transform: translateY(-1px); }
.stTabs [aria-selected="true"] {
    color: var(--text-hi) !important;
    background: linear-gradient(90deg, rgba(168,85,247,.16), rgba(236,72,153,.16)) !important;
    border-radius: 12px 12px 0 0 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, var(--purple), var(--pink), var(--orange)) !important;
    height: 3px !important;
    box-shadow: 0 0 10px rgba(236,72,153,.6);
}

.stContainer, div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 20px !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-radius: 20px !important;
    border-color: var(--border) !important;
    background: rgba(255,255,255,.02) !important;
}

.stAlert { border-radius: 14px !important; backdrop-filter: blur(8px); }

::selection { background: rgba(236,72,153,.35); color: #fff; }
</style>
""", unsafe_allow_html=True)



# ── Cached loaders ─────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading emotion models…")
def load_predictor():
    """Returns (predictor, None) or (None, error_message)."""
    try:
        return EmotionPredictor(), None
    except ModelNotReadyError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading models: {exc}"


def _get_api_key() -> str:
    """Always re-reads .env so a key change takes effect without restarting.
    Explicitly uses GEMINI_API_KEY and ignores any GOOGLE_API_KEY in the env."""
    load_dotenv(override=True)
    return os.getenv("GEMINI_API_KEY", "").strip()


def _call_gemini(prompt: str, temperature: float = 0.7) -> str:
    """
    Calls Gemini API directly (no caching).
    Tries models in order of quota availability.
    On 429 quota errors, automatically falls back to the next model.
    Returns the generated text, or a user-friendly error string.
    """
    api_key = _get_api_key()
    if not api_key or api_key == "your_gemini_api_key_here":
        return "⚠️ **Gemini API key not configured.** Add your key to the `.env` file."

    # Explicitly unset GOOGLE_API_KEY for this call so the SDK uses our key
    old_google_key = os.environ.pop("GOOGLE_API_KEY", None)

    # Model priority list — ordered by quota availability
    MODELS_TO_TRY = [
        "gemini-2.5-flash",        # most capable, separate quota pool
        "gemini-2.0-flash-lite",   # lightest quota usage
        "gemini-2.0-flash",        # standard
    ]

    last_error = ""
    result = None
    try:
        from google import genai as genai_v2
        from google.genai import types as genai_types
        client = genai_v2.Client(api_key=api_key)

        for model_name in MODELS_TO_TRY:
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=512,
                    ),
                )
                result = resp.text.strip()
                break
            except Exception as exc:
                last_error = str(exc)
                if "429" in last_error or "RESOURCE_EXHAUSTED" in last_error or "quota" in last_error.lower():
                    logging.warning("Model %s quota exceeded, trying next…", model_name)
                    continue
                break   # non-quota error — stop
    finally:
        # Restore GOOGLE_API_KEY if it was set before
        if old_google_key is not None:
            os.environ["GOOGLE_API_KEY"] = old_google_key

    if result is not None:
        return result

    if "429" in last_error or "RESOURCE_EXHAUSTED" in last_error:
        return (
            "⚠️ **Gemini quota exceeded** on all available models. "
            "Free tier limits reset after a short wait. "
            "Click **🔄 Regenerate** in a minute, or "
            "[check your quota here](https://ai.google.dev/gemini-api/docs/rate-limits)."
        )
    if "404" in last_error or "not found" in last_error.lower():
        return (
            "⚠️ **Gemini model not available** for this API key. "
            "This is usually a key or region mismatch. "
            "Check your key in `.env` and try again."
        )
    return f"⚠️ Guidance generation failed: {last_error[:200]}"


@st.cache_resource(show_spinner="Checking Gemini connection…")
def load_gemini():
    """
    Returns True if a valid API key exists, False otherwise.
    Actual calls go through _call_gemini() which always reads the fresh key.
    """
    key = _get_api_key()
    return bool(key and key != "your_gemini_api_key_here")


# ── Session state ──────────────────────────────────────────────────────────
for k, v in {
    "result": None, "guidance": None,
    "role": "Learner", "subject": SUBJECT_OPTIONS[0],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

predictor, load_error = load_predictor()
gemini_ready = load_gemini()   # bool: True if key present


# ══════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════

def _badge(label: str, cls: str = "badge-ok") -> str:
    return f'<span class="badge {cls}">{label}</span>'


def _section_head(icon: str, label: str, c1: str = "var(--purple)", c2: str = "var(--pink)") -> None:
    grad = f"linear-gradient(90deg, {c1}, {c2})"
    st.markdown(
        f'<div class="section-head">'
        f'<span class="icon-badge" style="box-shadow:0 4px 14px rgba(0,0,0,.35), inset 0 0 0 1px {c1}33;">{icon}</span>'
        f'<span class="label" style="background:{grad};background-clip:text;-webkit-background-clip:text">'
        f'{label}</span></div>',
        unsafe_allow_html=True,
    )


def _style_fig(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#CFCFF0",
        font_family="Segoe UI, sans-serif",
    )
    return fig


def _generate_guidance(text: str, prediction: dict, role: str,
                       subject: str, temperature: float = 0.7) -> str:
    TONE = {
        "Confused":   "Be clarifying and patient. Break things down step by step.",
        "Frustrated": "Validate the struggle first, then offer a concise next step.",
        "Curious":    "Be enthusiastic. Encourage exploration; ask a follow-up question.",
        "Confident":  "Affirm their momentum and suggest a natural next challenge.",
        "Excited":    "Match their energy but channel it into one focused action.",
        "Anxious":    "Be calm and reassuring. Offer small, manageable next steps.",
        "Neutral":    "Be warm and factual. Provide clear, practical guidance.",
    }
    primary  = prediction["primary"]
    conf     = prediction["primary_confidence"]
    is_mixed = prediction["is_mixed"]
    secondary   = prediction.get("secondary")
    sec_conf = prediction.get("secondary_confidence")

    mixed_note = ""
    if is_mixed and secondary:
        mixed_note = (
            f"\nAlso showing signs of **{secondary}** ({sec_conf:.0%}). "
            "Acknowledge both emotional states."
        )

    role_line = (
        "You are responding directly to a **student** who needs support."
        if role == "Learner"
        else "You are advising an **educator/TA** on how best to respond."
    )

    prompt = f"""You are an empathetic AI learning coach.
{role_line}

Subject: {subject}
Detected emotion: **{primary}** ({conf:.0%} confidence){mixed_note}
Tone guidance: {TONE.get(primary, '')}

Student message:
\"\"\"{text}\"\"\"

Write a concise, empathetic, actionable response (3-5 sentences or short bullets).
- Open by acknowledging the emotional state.
- Give 1-2 concrete next steps tailored to {subject}.
- Keep language accessible and encouraging.
- Use light markdown (bold key terms, bullets where helpful).
"""

    if not gemini_ready:
        return (
            f"**Note:** Gemini API key not configured — add `GEMINI_API_KEY` to `.env`.\n\n"
            f"Detected emotion: **{primary}** ({conf:.0%} confidence)."
        )

    return _call_gemini(prompt, temperature=temperature)


def _log_interaction(result: dict, role: str, subject: str, guidance: str) -> None:
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        write_header = not LOG_FILE.exists()
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if write_header:
                w.writeheader()
            bilstm = result.get("bilstm", {})
            bert   = result.get("bert",   {})
            final  = result.get("final",  {})
            w.writerow({
                "timestamp":       datetime.now().isoformat(timespec="seconds"),
                "input_text":      result.get("input_text", ""),
                "role":            role,
                "subject":         subject,
                "bilstm_primary":  bilstm.get("primary", ""),
                "bilstm_conf":     round(bilstm.get("primary_confidence", 0), 4),
                "bilstm_mixed":    bilstm.get("is_mixed", False),
                "bilstm_secondary":bilstm.get("secondary") or "",
                "bert_primary":    bert.get("primary", ""),
                "bert_conf":       round(bert.get("primary_confidence", 0), 4),
                "bert_mixed":      bert.get("is_mixed", False),
                "bert_secondary":  bert.get("secondary") or "",
                "final_primary":   final.get("primary", ""),
                "final_conf":      round(final.get("primary_confidence", 0), 4),
                "final_mixed":     final.get("is_mixed", False),
                "final_secondary": final.get("secondary") or "",
                "gemini_response": guidance.replace("\n", " "),
            })
    except Exception as exc:
        logging.error("Logging failed: %s", exc)


def _load_logs() -> pd.DataFrame:
    if not LOG_FILE.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(LOG_FILE)
        df["final_conf"] = pd.to_numeric(df.get("final_conf", pd.Series()), errors="coerce")
        return df
    except Exception:
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
st.markdown('<div class="eyebrow">Emotion AI · Learning Companion</div>', unsafe_allow_html=True)
st.markdown('<p class="title">🧠 Emotion-Aware Learning Support Engine</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Paste a student message → detect emotions → '
    'get AI-generated personalised guidance.</p>',
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════
# MODELS NOT READY — show setup instructions and stop
# ══════════════════════════════════════════════════════════════════════════
if predictor is None:
    st.error("⚠️ Models not ready — training required before the app can run.")
    st.markdown('<div class="setup-box">', unsafe_allow_html=True)
    st.markdown("### 🔧 Setup Instructions")
    st.markdown(
        "The trained model files were not found. "
        "Run the training script to generate them:\n"
    )
    st.code("# Train both models (recommended)\npython src/train.py --model both", language="bash")
    st.markdown("Or train each model separately:")
    st.code(
        "python src/train.py --model bilstm\n"
        "python src/train.py --model bert",
        language="bash",
    )
    st.markdown("**Expected output files after training:**")
    st.code(
        "models/bilstm/bilstm_emotion_model.h5\n"
        "models/bilstm/tokenizer.pkl\n"
        "models/bert_emotion_model_final/config.json\n"
        "models/bert_emotion_model_final/pytorch_model.bin",
        language="text",
    )
    if load_error:
        with st.expander("Technical error details"):
            st.code(load_error, language="text")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ── Status pills (only shown when models are loaded) ────────────────────────
gemini_dot = "dot-on" if gemini_ready else "dot-off"
gemini_lbl = "Gemini connected" if gemini_ready else "Gemini — no key"
st.markdown(
    '<div class="pill-row">'
    '<span class="pill"><span class="dot dot-on"></span>BiLSTM ready</span>'
    '<span class="pill"><span class="dot dot-on"></span>DistilBERT ready</span>'
    f'<span class="pill"><span class="dot {gemini_dot}"></span>{gemini_lbl}</span>'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()

# ══════════════════════════════════════════════════════════════════════════
# TABS — Analyze  |  Analytics
# ══════════════════════════════════════════════════════════════════════════
tab_analyze, tab_analytics = st.tabs(["🔍  Analyze", "📈  Analytics"])

with tab_analyze:
    # ── INPUT PANEL ──────────────────────────────────────────────────────
    _section_head("📝", "Input", "var(--purple)", "var(--pink)")

    with st.container(border=True):
        inp_col, cfg_col = st.columns([3, 1])

        with inp_col:
            user_text = st.text_area(
                "Student / educator message",
                placeholder=(
                    "e.g. I keep re-reading this section on derivatives "
                    "but I still don't understand why the chain rule works…"
                ),
                height=130,
                label_visibility="collapsed",
            )

        with cfg_col:
            st.session_state.role    = st.selectbox("Role",    ["Learner", "Educator / TA"])
            st.session_state.subject = st.selectbox("Subject", SUBJECT_OPTIONS)

        analyse_btn = st.button("🔍 Analyse", type="primary", width="stretch")

    # ── ANALYSIS ─────────────────────────────────────────────────────────
    if analyse_btn:
        if not user_text.strip():
            st.error("Please enter some text before analysing.")
        else:
            with st.spinner("Running emotion detection…"):
                result = predictor.predict(user_text)

            if not result["ok"]:
                st.error(result["error"])
            else:
                st.session_state.result = result
                with st.spinner("Generating AI guidance…"):
                    guidance = _generate_guidance(
                        user_text,
                        result["final"],
                        st.session_state.role,
                        st.session_state.subject,
                    )
                st.session_state.guidance = guidance
                _log_interaction(
                    result,
                    st.session_state.role,
                    st.session_state.subject,
                    guidance,
                )

    # ── RESULTS PANEL ────────────────────────────────────────────────────
    if st.session_state.result is not None:
        result = st.session_state.result
        st.divider()
        _section_head("📊", "Results", "var(--pink)", "var(--orange)")

        mc1, mc2 = st.columns(2)

        for col, key, title in [(mc1, "bilstm", "BiLSTM"), (mc2, "bert", "DistilBERT")]:
            r     = result[key]
            emoji = EMOTION_EMOJI.get(r["primary"], "")
            color = EMOTION_COLORS.get(r["primary"], "#888")

            with col:
                mixed_html = ""
                if r["is_mixed"]:
                    mixed_html = (
                        f'&nbsp;<span class="badge badge-mixed">'
                        f'also {r["secondary"]} {r["secondary_confidence"]:.0%}</span>'
                    )
                pct = r["primary_confidence"] * 100
                st.markdown(
                    f'<div class="card">'
                    f'<div class="card-title">{title}</div>'
                    f'<span class="emotion-line" style="color:{color}">{emoji} {r["primary"]}</span>'
                    f'<div class="conf-line">{r["primary_confidence"]:.1%} confidence{mixed_html}</div>'
                    f'<div class="meter-track"><div class="meter-fill" '
                    f'style="--pct:{pct:.1f}%;background:linear-gradient(90deg,{color}AA,{color})"></div></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Horizontal bar chart — all 7 class scores
                scores_df = (
                    pd.DataFrame({
                        "Emotion": list(r["all_scores"].keys()),
                        "Score":   list(r["all_scores"].values()),
                    })
                    .sort_values("Score", ascending=True)
                )
                fig = px.bar(
                    scores_df, x="Score", y="Emotion", orientation="h",
                    color="Emotion", color_discrete_map=EMOTION_COLORS,
                    height=220,
                )
                fig.update_layout(
                    margin=dict(l=0, r=0, t=4, b=4),
                    showlegend=False,
                    xaxis=dict(range=[0, 1], tickformat=".0%"),
                )
                _style_fig(fig)
                st.plotly_chart(fig, width="stretch")

        # ── Final prediction ────────────────────────────────────────────
        final   = result["final"]
        f_emoji = EMOTION_EMOJI.get(final["primary"], "")
        f_color = EMOTION_COLORS.get(final["primary"], "#888")
        mixed_html = ""
        if final["is_mixed"]:
            mixed_html = (
                f'&nbsp;<span class="badge badge-mixed">'
                f'mixed: {final["secondary"]} {final["secondary_confidence"]:.0%}</span>'
            )
        f_pct = final["primary_confidence"] * 100
        st.markdown(
            f'<div class="final-card" style="border:1px solid {f_color}66;">'
            f'<div class="card-title">🏆 Final Prediction</div>'
            f'<span class="emotion-line" style="color:{f_color}">{f_emoji} {final["primary"]}</span>'
            f'&nbsp;<span style="color:var(--text-lo);font-size:.9rem">'
            f'({final["primary_confidence"]:.1%})</span>'
            f'{mixed_html}'
            f'<div class="meter-track" style="max-width:340px;height:10px;">'
            f'<div class="meter-fill" style="--pct:{f_pct:.1f}%;'
            f'background:linear-gradient(90deg,{f_color}AA,{f_color})"></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Guidance panel ───────────────────────────────────────────────
        st.divider()
        _section_head("💬", "AI Guidance", "var(--orange)", "var(--purple)")

        _, regen_col = st.columns([5, 1])
        with regen_col:
            regen = st.button("🔄 Regenerate", width="stretch")

        if regen:
            with st.spinner("Regenerating guidance…"):
                new_g = _generate_guidance(
                    result["input_text"],
                    result["final"],
                    st.session_state.role,
                    st.session_state.subject,
                    temperature=0.9,
                )
            st.session_state.guidance = new_g
            _log_interaction(
                result, st.session_state.role, st.session_state.subject, new_g
            )

        st.markdown(
            f'<div class="guidance-box">{st.session_state.guidance}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Enter a message above and click **Analyse** to see results here.")

# ══════════════════════════════════════════════════════════════════════════
# ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════
with tab_analytics:
    _section_head("📈", "Analytics", "var(--purple)", "var(--orange)")

    df = _load_logs()
    total = len(df)

    m1, m2, m3, m4 = st.columns(4)
    most_common = (
        df["final_primary"].mode().iloc[0]
        if total > 0 and "final_primary" in df.columns else "—"
    )
    mixed_rate = (
        df["final_mixed"].map({"True": True, "False": False}).fillna(False).mean()
        if total > 0 and "final_mixed" in df.columns else 0.0
    )
    avg_conf = (
        df["final_conf"].mean()
        if total > 0 and "final_conf" in df.columns else 0.0
    )

    for col, label, value in [
        (m1, "Total Analyses",     str(total)),
        (m2, "Top Emotion",        f"{EMOTION_EMOJI.get(most_common, '')} {most_common}"),
        (m3, "Mixed Emotion Rate", f"{mixed_rate:.0%}"),
        (m4, "Avg Confidence",     f"{avg_conf:.0%}"),
    ]:
        with col:
            st.metric(label, value)

    st.write("")
    ch1, ch2 = st.columns(2)

    # Donut chart
    with ch1:
        if total > 0 and "final_primary" in df.columns:
            counts = df["final_primary"].value_counts()
            for e in EMOTION_CLASSES:
                if e not in counts:
                    counts[e] = 0
            fig_donut = go.Figure(go.Pie(
                labels=counts.index.tolist(),
                values=counts.values.tolist(),
                hole=0.6,
                marker_colors=[EMOTION_COLORS.get(e, "#888") for e in counts.index],
                textinfo="percent+label",
            ))
            fig_donut.update_layout(
                title="Emotion Distribution", showlegend=False,
                margin=dict(t=40, b=10, l=10, r=10),
            )
        else:
            fig_donut = go.Figure()
            fig_donut.add_annotation(
                text="No data yet — run some analyses first.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            )
            fig_donut.update_layout(title="Emotion Distribution")
        _style_fig(fig_donut)
        with st.container(border=True):
            st.plotly_chart(fig_donut, width="stretch")

    # Confidence trend
    with ch2:
        if total > 0 and "final_conf" in df.columns:
            plot_df = df.reset_index(drop=True)
            plot_df["#"] = plot_df.index + 1
            fig_trend = px.scatter(
                plot_df, x="#", y="final_conf",
                color="final_primary", color_discrete_map=EMOTION_COLORS,
                labels={
                    "final_conf": "Confidence",
                    "#": "Interaction #",
                    "final_primary": "Emotion",
                },
                height=300,
            )
            rolling = plot_df["final_conf"].rolling(5, min_periods=1).mean()
            fig_trend.add_trace(go.Scatter(
                x=plot_df["#"], y=rolling, mode="lines", name="Avg(5)",
                line=dict(color="white", width=2, dash="dot"),
            ))
            fig_trend.update_layout(
                title="Confidence Over Time",
                yaxis=dict(range=[0, 1], tickformat=".0%"),
                margin=dict(t=40, b=20, l=40, r=10),
            )
        else:
            fig_trend = go.Figure()
            fig_trend.add_annotation(
                text="No data yet — run some analyses first.",
                x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
            )
            fig_trend.update_layout(title="Confidence Over Time")
        _style_fig(fig_trend)
        with st.container(border=True):
            st.plotly_chart(fig_trend, width="stretch")
