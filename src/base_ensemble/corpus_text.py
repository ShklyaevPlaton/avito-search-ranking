"""Corpus-trained lexical and latent semantic features for Avito ranking."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from snowballstemmer import stemmer

from run_ranking_v2 import KEYS, active_searches, baseline, fit_expected_gain, get_features

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / ".ranker_test_data/train.csv.gz"
TEST_PATH = ROOT / ".ranking_audit/test.csv.gz"
REFERENCE = {3: 0.2944388306195841, 4: 0.2972339564335485}
RANKED_COLUMNS = ("corpus_word_cosine", "corpus_char_cosine", "corpus_char_lsa", "corpus_stem_coverage")
TOKENIZE = baseline.TOKEN_RE.findall
RUSSIAN = stemmer("russian")


def normalize_text(value):
    return " ".join(TOKENIZE(value.casefold().replace("ё", "е")))


@lru_cache(maxsize=131_072)
def stem(word):
    if any("а" <= c <= "я" for c in word):
        return RUSSIAN.stemWord(word)
    return word


def stem_text(value):
    return " ".join(stem(word) for word in value.split())


class CorpusText:
    def fit(self, train_path):
        rng = np.random.default_rng(42)
        sampled_titles = []
        sampled_queries = set()
        for chunk in pd.read_csv(
            train_path, usecols=["day", "query", "title"], chunksize=250_000, dtype={"day": "int8"},
        ):
            early = chunk["day"].lt(3).to_numpy()
            keep = early & (rng.random(len(chunk)) < 0.095)
            sampled_titles.extend(chunk.loc[keep, "title"].dropna().map(normalize_text))
            sampled_queries.update(chunk.loc[early, "query"].dropna().unique())
        documents = list(dict.fromkeys(sampled_titles + [normalize_text(q) for q in sorted(sampled_queries)]))

        self.characters = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), min_df=3, max_features=48_000,
            sublinear_tf=True, lowercase=False, dtype=np.float32,
        )
        self.words = TfidfVectorizer(
            analyzer="word", token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 1),
            min_df=2, max_features=50_000, lowercase=False, dtype=np.float32,
        )
        char_matrix = self.characters.fit_transform(documents)
        self.latent = TruncatedSVD(n_components=64, n_iter=5, random_state=42).fit(char_matrix)
        del char_matrix
        self.words.fit(stem_text(document) for document in documents)
        print(f"Text vocabulary + LSA fitted on {len(documents):,} documents from days 0–2", flush=True)
        return self

    def __call__(self, query, title):
        query_codes, queries = pd.factorize(query.fillna(""), sort=False)
        query_processed = [normalize_text(text) for text in queries]
        q_char = self.characters.transform(query_processed)
        q_word = self.words.transform(stem_text(text) for text in query_processed)
        q_lsa = normalize(self.latent.transform(q_char), copy=False)
        names = (
            "corpus_word_cosine", "corpus_char_cosine", "corpus_char_lsa", "corpus_stem_coverage",
            "corpus_stem_precision", "corpus_char_coverage", "corpus_semantic_gap",
        )
        output = np.empty((len(query_codes), len(names)), dtype=np.float32)

        for start in range(0, len(query_codes), 30_000):
            end = min(start + 30_000, len(query_codes))
            texts = [normalize_text(text) for text in title.iloc[start:end].fillna("")]
            title_char = self.characters.transform(texts)
            title_word = self.words.transform(stem_text(text) for text in texts)
            title_lsa = normalize(self.latent.transform(title_char), copy=False)
            codes = query_codes[start:end]
            query_word = q_word[codes]
            query_char = q_char[codes]
            word_cosine = np.asarray(query_word.multiply(title_word).sum(axis=1)).ravel()
            char_cosine = np.asarray(query_char.multiply(title_char).sum(axis=1)).ravel()
            latent_cosine = np.einsum("ij,ij->i", q_lsa[codes], title_lsa)
            query_mass = np.asarray(query_word.sum(axis=1)).ravel()
            title_mass = np.asarray(title_word.sum(axis=1)).ravel()
            query_char_mass = np.asarray(query_char.sum(axis=1)).ravel()
            matched_query = np.asarray(query_word.multiply(title_word.sign()).sum(axis=1)).ravel()
            matched_title = np.asarray(title_word.multiply(query_word.sign()).sum(axis=1)).ravel()
            matched_char = np.asarray(query_char.multiply(title_char.sign()).sum(axis=1)).ravel()
            output[start:end] = np.column_stack((
                word_cosine, char_cosine, latent_cosine,
                matched_query / np.maximum(query_mass, 1e-8),
                matched_title / np.maximum(title_mass, 1e-8),
                matched_char / np.maximum(query_char_mass, 1e-8),
                latent_cosine - char_cosine,
            ))

        return {name: output[:, idx] for idx, name in enumerate(names)}


