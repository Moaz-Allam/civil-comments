"""
pipeline.py -- turns one raw comment into the 233 numbers the Phase 4 networks were trained on.

It must match training exactly, so it reuses the training code and the saved training parameters:

  1. clean the text          clean_text / bow_text, copied unchanged from prep/03_clean_preprocess.py
                             (that script runs the whole cleaning job when imported, so it cannot be imported)
  2. 33 tabular features     the 12 text statistics of prep/textfeat.py, transformed and z-scored with
                             data/clean/preprocessing_params.json, + reply flag + 20 publication columns
  3. 100 Word2Vec numbers    mean of the comment's known word vectors (prep/04_word2vec.py), z-scored
  4. 100 PV-DBOW numbers     Doc2Vec infer_vector with 20 epochs (prep/07_doc2vec.py), z-scored
  5. join                    tabular, then Word2Vec, then PV-DBOW (the column order of the training pack)

`app/check_app.py` checks steps 1-5 against the stored test-split features.
"""
import html
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prep"))
from textfeat import text_stats  # noqa: E402  (same statistics as training)

CLEAN = os.path.join(ROOT, "data", "clean")
PARAMS_PATH = os.path.join(CLEAN, "preprocessing_params.json")
W2V_DIR = os.path.join(CLEAN, "w2v")
D2V_DIR = os.path.join(CLEAN, "doc2vec_dbow")

W2V_TOKEN = re.compile(r"\b[a-z]+\b")   # token pattern of prep/04_word2vec.py
D2V_EMPTY = "xxempty"                   # placeholder for empty comments in prep/07_doc2vec.py
D2V_EPOCHS = 20                         # inference epochs used for every training row
D2V_SEED = 42                           # fixed seed, so the same comment always gets the same vector


# ---------------------------------------------------------------- 1. text cleaning (copied from prep/03)
CONTROL = "[\x01-\x08\x0b\x0c\x0e-\x1f​‌‍⁠﻿]"


def clean_text(s: pd.Series) -> pd.Series:
    """Light cleaning that keeps case and punctuation (prep/03_clean_preprocess.py)."""
    arr = pa.array(s.fillna(""), type=pa.string())
    arr = pc.replace_substring(arr, "\r\n", "\n")
    arr = pc.replace_substring(arr, "\r", "\n")
    arr = pc.utf8_normalize(arr, form="NFKC")
    arr = pc.replace_substring_regex(arr, CONTROL, "")
    arr = pc.replace_substring_regex(arr, "[\t\xa0 ]+", " ")
    arr = pc.replace_substring_regex(arr, " *\n *", "\n")
    arr = pc.replace_substring_regex(arr, "\n{3,}", "\n\n")
    arr = pc.utf8_trim_whitespace(arr)
    out = pd.Series(arr.to_pandas(types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get), index=s.index)
    m = out.str.contains(r"&(?:[a-zA-Z]+|#\d+);", regex=True)
    out.loc[m] = out.loc[m].map(html.unescape)
    return out


def bow_text(s: pd.Series) -> pd.Series:
    """Lower case, placeholders for links / masked words / numbers, letters only (prep/03)."""
    arr = pa.array(s, type=pa.string())
    arr = pc.utf8_lower(arr)
    arr = pc.replace_substring_regex(arr, r"https?://\S+|www\.\S+", " xxurl ")
    arr = pc.replace_substring_regex(arr, r"\w*\w\*+\w*|\w\*{2,}\w*", " xxmasked ")
    arr = pc.replace_substring_regex(arr, "[‘’ʼ`]", "'")
    for pat, rep in [(r"\bwon't\b", "will not"), (r"\bcan't\b", "cannot"), (r"n't\b", " not"),
                     (r"'ll\b", " will"), (r"'re\b", " are"), (r"'ve\b", " have"),
                     (r"'m\b", " am"), (r"'d\b", " would"), (r"'s\b", "")]:
        arr = pc.replace_substring_regex(arr, pat, rep)
    arr = pc.replace_substring(arr, "'", "")
    arr = pc.replace_substring_regex(arr, r"[0-9]+(?:[.,][0-9]+)*", " xxnum ")
    arr = pc.replace_substring_regex(arr, r"[^a-z\s]+", " ")
    arr = pc.replace_substring_regex(arr, r"\s+", " ")
    arr = pc.utf8_trim_whitespace(arr)
    return pd.Series(arr.to_pandas(types_mapper={pa.string(): pd.StringDtype("pyarrow")}.get), index=s.index)


# ---------------------------------------------------------------- the pipeline
class FeaturePipeline:
    """Loads the saved training parameters and embeddings once; `features()` is called per comment."""

    def __init__(self):
        from gensim.models import Doc2Vec, KeyedVectors

        self.params = json.load(open(PARAMS_PATH, encoding="utf8"))
        self.columns = self.params["feature_columns"]                       # 33 names, training order
        self.stats = self.params["text_stats"]                              # 12 statistics
        self.publications = [str(p) for p in self.params["publication_one_hot"]["categories"]]

        self.w2v = KeyedVectors.load(os.path.join(W2V_DIR, "word2vec.kv"), mmap="r")
        self.w2v_mu, self.w2v_sd = self._scaler(W2V_DIR)
        # mmap="r": the 711 MB of stored training-comment vectors are not read into memory;
        # inference for a new comment does not use them.
        self.d2v = Doc2Vec.load(os.path.join(D2V_DIR, "doc2vec.model"), mmap="r")
        self.d2v_mu, self.d2v_sd = self._scaler(D2V_DIR)
        self.n_inputs = len(self.columns) + self.w2v.vector_size + self.d2v.vector_size   # 233

    @staticmethod
    def _scaler(folder):
        mu = np.load(os.path.join(folder, "scaler_mean.npy")).astype(np.float64)
        sd = np.load(os.path.join(folder, "scaler_std.npy")).astype(np.float64)
        return mu, sd

    def publication_column(self, publication):
        """Publication id -> its one-hot column; anything unknown or missing -> 'other'."""
        if publication is None:
            return "f_pub_other"
        p = str(publication).strip()
        return f"f_pub_{p}" if p in self.publications else "f_pub_other"

    # --- step 2: 33 tabular features
    def tabular(self, text: str, is_reply: bool, publication) -> np.ndarray:
        raw = text_stats(pd.Series([text]))
        values = {}
        for name, p in self.stats.items():
            x = float(raw[name].iloc[0])
            if p["transform"].startswith("clip"):
                x = min(max(x, p["clip"][0]), p["clip"][1])
            else:                                                            # "log1p then z-score"
                x = np.log1p(x)
            values[f"f_{name}"] = (x - p["mean"]) / p["std"]
        values["f_is_reply"] = 1.0 if is_reply else 0.0
        pub = self.publication_column(publication)
        for c in self.columns:
            if c.startswith("f_pub_"):
                values[c] = 1.0 if c == pub else 0.0
        return np.array([values[c] for c in self.columns], dtype=np.float64)

    # --- step 3: Word2Vec mean
    def word2vec(self, bow: str) -> np.ndarray:
        known = [w for w in W2V_TOKEN.findall(bow) if w in self.w2v.key_to_index]
        v = np.mean([self.w2v[w] for w in known], axis=0) if known else np.zeros(self.w2v.vector_size)
        return (v - self.w2v_mu) / self.w2v_sd

    # --- step 4: PV-DBOW vector
    def doc2vec(self, bow: str) -> np.ndarray:
        words = (bow.strip() or D2V_EMPTY).split()
        self.d2v.random = np.random.RandomState(D2V_SEED)   # same comment -> same vector (gensim needs RandomState)
        v = self.d2v.infer_vector(words, epochs=D2V_EPOCHS)
        return (v - self.d2v_mu) / self.d2v_sd

    def features(self, text: str, is_reply: bool = False, publication=None, already_clean=False) -> np.ndarray:
        """Raw comment -> 233 float32 inputs, in training order.

        already_clean=True skips step 1, for text that is already the output of clean_text (check_app.py
        uses the stored test text). Cleaning is not always idempotent: when a zero-width character sat
        between a letter and its accent, training normalised first and removed the character after,
        so a second pass would join the accent onto the letter and change a few features."""
        clean = text if already_clean else clean_text(pd.Series([text])).iloc[0]
        bow = bow_text(pd.Series([clean])).iloc[0]
        x = np.concatenate([self.tabular(clean, is_reply, publication), self.word2vec(bow), self.doc2vec(bow)])
        return x.astype(np.float32)
