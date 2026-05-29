"""Generate embeddings via OpenAI API."""

from __future__ import annotations

import os
from typing import List

from langchain_openai import OpenAIEmbeddings

from config import EMBEDDING_MODEL


def _embeddings() -> OpenAIEmbeddings:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    return _embeddings().embed_documents(texts)


def embed_query(query: str) -> List[float]:
    return _embeddings().embed_query(query)
