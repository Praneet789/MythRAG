from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
import os

from ..core.rag import RAGPipeline

router = APIRouter()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 4

class SourceDoc(BaseModel):
    id: str
    title: str
    culture: str
    text: str
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceDoc]

rag = RAGPipeline(
    index_dir=os.path.join(os.path.dirname(__file__), "..", "..", "data", "index"),
    corpus_path=os.path.join(os.path.dirname(__file__), "..", "..", "data", "corpus", "myths.jsonl"),
)

@router.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    answer, hits = rag.answer(req.query, top_k=req.top_k)
    return QueryResponse(
        answer=answer,
        sources=[SourceDoc(**h) for h in hits]
    )
