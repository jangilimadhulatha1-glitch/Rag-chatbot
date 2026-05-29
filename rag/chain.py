"""RAG answer generation with Groq chat models."""

from __future__ import annotations

import os
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import GROQ_CHAT_MODEL, TOP_K
from rag.embeddings import embed_query
from rag.store import load_knowledge_base, search


SYSTEM_PROMPT = """You are a helpful study assistant for a college RAG demo project.
Answer ONLY using the provided context from uploaded PDF documents.
If the answer is not in the context, say you don't know based on the uploaded documents.
Keep answers clear, concise, and student-friendly.
When relevant, mention which source file the information came from."""


def _format_context(chunks: List[Dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {i}] File: {chunk['source']} | Page: {chunk['page']} | "
            f"Relevance: {chunk['score']:.3f}\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def ask(question: str, top_k: int = TOP_K) -> Dict:
    kb = load_knowledge_base()
    if not kb.get("chunks"):
        return {
            "answer": "No documents are indexed yet. Upload PDFs and click **Build / Refresh Index**.",
            "sources": [],
        }

    query_embedding = embed_query(question)
    hits = search(kb, query_embedding, top_k=top_k)

    context = _format_context(hits)
    llm = ChatGroq(
        model=GROQ_CHAT_MODEL,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
        ),
    ]
    response = llm.invoke(messages)

    sources = [
        {
            "source": h["source"],
            "page": h["page"],
            "score": round(h["score"], 3),
            "preview": h["text"][:220] + ("..." if len(h["text"]) > 220 else ""),
        }
        for h in hits
    ]

    return {"answer": response.content, "sources": sources}
