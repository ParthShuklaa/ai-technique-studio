"""Retrieval: chunk documents, embed them, find the chunks that answer a question."""
import re

import numpy as np


def chunk_documents(docs: dict, max_words: int = 40):
    """Split each document into chunks of about max_words words, on sentence boundaries."""
    chunks = []
    for name, text in docs.items():
        body = re.sub(r"^#.*\n", "", text).strip()          # drop the markdown title
        sentences = re.split(r"(?<=[.!?])\s+", body)
        current, n = [], 0
        for s in sentences:
            current.append(s)
            if sum(len(x.split()) for x in current) >= max_words:
                chunks.append({"id": f"{name}#{n}", "source": name, "text": " ".join(current)}); n += 1
                current = []
        if current:
            chunks.append({"id": f"{name}#{n}", "source": name, "text": " ".join(current)})
    return chunks


class Embedder:
    """Sentence embeddings with all-MiniLM-L6-v2. Falls back to TF-IDF if the model can't be downloaded."""

    def __init__(self, prefer_model=True):
        self.kind = "tfidf"
        self._model = None
        if prefer_model:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer("all-MiniLM-L6-v2")
                self.kind = "all-MiniLM-L6-v2"
            except Exception:
                self._model = None

    def fit(self, texts):
        if self._model is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        return self

    def encode(self, texts):
        if self._model is not None:
            return np.asarray(self._model.encode(list(texts), normalize_embeddings=True))
        v = self._tfidf.transform(texts).toarray()
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


class RagIndex:
    def __init__(self, docs: dict, chunk_words: int = 40, embedder: Embedder = None):
        self.chunks = chunk_documents(docs, chunk_words)
        self.embedder = (embedder or Embedder()).fit([c["text"] for c in self.chunks])
        self.vectors = self.embedder.encode([c["text"] for c in self.chunks])

    def retrieve(self, question: str, k: int = 2, min_score: float = 0.05):
        q = self.embedder.encode([question])[0]
        scores = self.vectors @ q
        order = np.argsort(scores)[::-1][:k]
        return [{**self.chunks[i], "score": round(float(scores[i]), 3)} for i in order if scores[i] >= min_score]
