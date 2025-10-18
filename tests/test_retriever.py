import os
import json
import numpy as np
from app.core.retriever import embed, build_index, LocalIndex


def test_embed_deterministic():
    t = "Zeus sent a flood"
    v1 = embed(t)
    v2 = embed(t)
    assert np.allclose(v1, v2)


def test_build_and_search(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    index_dir = tmp_path / "index"
    with open(corpus, "w", encoding="utf-8") as f:
        f.write(json.dumps({"id": "a", "title": "A", "culture": "Greek", "text": "Zeus and flood"}) + "\n")
        f.write(json.dumps({"id": "b", "title": "B", "culture": "Norse", "text": "Ymir and blood deluge"}) + "\n")
    build_index(str(corpus), str(index_dir))
    idx = LocalIndex()
    idx.load(str(index_dir))
    hits = idx.search(embed("flood"), top_k=1)
    assert len(hits) == 1
    i, score = hits[0]
    assert score > 0
