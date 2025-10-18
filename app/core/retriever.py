import os
import json
import math
import hashlib
from typing import List, Tuple, Dict, Any
import numpy as np

# Simple locality-sensitive hashing style bag-of-char-3grams embedding

def char_ngrams(text: str, n: int = 3) -> List[str]:
    t = f"<{text.lower()}>"
    return [t[i:i+n] for i in range(max(0, len(t)-n+1))]


def hash_vec(tokens: List[str], dim: int = 768, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Pre-generate random vectors for buckets
    # But to keep deterministic per token, we hash token to bucket index
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokens:
        h = int(hashlib.sha256(tok.encode()).hexdigest(), 16)
        idx = h % dim
        sign = 1 if (h >> 1) % 2 == 0 else -1
        vec[idx] += sign
    # l2 normalize
    norm = np.linalg.norm(vec) + 1e-8
    return vec / norm


def embed(text: str, dim: int = 768) -> np.ndarray:
    return hash_vec(char_ngrams(text), dim=dim)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8)))


class LocalIndex:
    def __init__(self, dim: int = 768):
        self.dim = dim
        self.vectors: np.ndarray | None = None
        self.meta: List[Dict[str, Any]] = []

    def add(self, vec: np.ndarray, meta: Dict[str, Any]):
        if self.vectors is None:
            self.vectors = vec.reshape(1, -1)
        else:
            self.vectors = np.vstack([self.vectors, vec.reshape(1, -1)])
        self.meta.append(meta)

    def search(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[int, float]]:
        if self.vectors is None or len(self.meta) == 0:
            return []
        # compute cosine similarity in batch
        q = query_vec.reshape(1, -1)
        # normalize vectors
        A = self.vectors
        A_norm = np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
        q_norm = np.linalg.norm(q) + 1e-8
        sims = (A @ q.T).reshape(-1) / (A_norm.reshape(-1) * q_norm)
        idxs = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in idxs]

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        if self.vectors is None:
            np.save(os.path.join(path, "vectors.npy"), np.zeros((0, self.dim), dtype=np.float32))
        else:
            np.save(os.path.join(path, "vectors.npy"), self.vectors.astype(np.float32))
        with open(os.path.join(path, "meta.jsonl"), "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def load(self, path: str):
        vec_path = os.path.join(path, "vectors.npy")
        meta_path = os.path.join(path, "meta.jsonl")
        if not os.path.exists(vec_path) or not os.path.exists(meta_path):
            return False
        self.vectors = np.load(vec_path)
        self.meta = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for line in f:
                self.meta.append(json.loads(line))
        return True


def build_index(corpus_path: str, index_dir: str, dim: int = 768) -> LocalIndex:
    idx = LocalIndex(dim=dim)
    with open(corpus_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            rec = json.loads(line)
            text = rec["text"]
            vec = embed(text, dim=dim)
            meta = {
                "id": rec.get("id", str(i)),
                "title": rec.get("title", f"doc-{i}"),
                "culture": rec.get("culture", "unknown"),
                "text": text,
            }
            idx.add(vec, meta)
    idx.save(index_dir)
    return idx
