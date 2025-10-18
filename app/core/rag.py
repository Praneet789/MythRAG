import os
import json
from typing import List, Tuple, Dict, Any

from .retriever import LocalIndex, embed, build_index

try:
    import httpx
    import os
except Exception:
    httpx = None

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class RAGPipeline:
    def __init__(self, index_dir: str, corpus_path: str, dim: int = 768):
        self.index_dir = index_dir
        self.corpus_path = corpus_path
        self.dim = dim
        self.index = LocalIndex(dim=dim)
        # try load, else build
        if not self.index.load(index_dir):
            if os.path.exists(corpus_path):
                self.index = build_index(corpus_path, index_dir, dim=dim)
            else:
                # Empty index; user should run ingestion
                pass

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        qv = embed(query, dim=self.dim)
        hits = self.index.search(qv, top_k=top_k)
        out = []
        for i, score in hits:
            m = self.index.meta[i]
            out.append({
                "id": m["id"],
                "title": m["title"],
                "culture": m["culture"],
                "text": m["text"],
                "score": float(score),
            })
        return out

    def synthesize(self, query: str, hits: List[Dict[str, Any]]) -> str:
        # If OpenAI key available, call chat completion for better synthesis; else fallback
        context_blocks = "\n\n".join([f"[{h['culture']}] {h['title']}: {h['text']}" for h in hits])
        prompt = (
            "You are a helpful comparative mythology assistant. Given the user's question and the provided mythic passages, "
            "write a concise, well-structured answer that compares across cultures and cites notable motifs. Keep it factual.\n\n"
            f"Question: {query}\n\nSource passages:\n{context_blocks}\n\nAnswer:"
        )
        if OPENAI_API_KEY and httpx is not None:
            try:
                headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
                body = {
                    "model": OPENAI_MODEL,
                    "messages": [
                        {"role": "system", "content": "You are a precise research assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.2,
                }
                resp = httpx.post("https://api.openai.com/v1/chat/completions", headers=headers, json=body, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception:
                pass
        # Fallback: simple extractive summary
        bullets = []
        for h in hits:
            snippet = h["text"]
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            bullets.append(f"- {h['culture']} – {h['title']}: {snippet}")
        if not bullets:
            return "No relevant passages found. Try re-ingesting the corpus."
        return "Here are relevant mythic references:\n" + "\n".join(bullets)

    def answer(self, query: str, top_k: int = 4) -> Tuple[str, List[Dict[str, Any]]]:
        hits = self.retrieve(query, top_k=top_k)
        ans = self.synthesize(query, hits)
        return ans, hits
