"""Load PDFs, chunk text, and update the JSON knowledge base."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, PDF_DIR
from rag.embeddings import embed_texts
from rag.store import (
    add_chunks,
    load_knowledge_base,
    load_manifest,
    remove_chunks_for_source,
    save_knowledge_base,
    save_manifest,
)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pdf_pages(path: Path) -> List[Tuple[int, str]]:
    reader = PdfReader(str(path))
    pages: List[Tuple[int, str]] = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append((index, text))
    return pages


def chunk_pages(pages: List[Tuple[int, str]]) -> Tuple[List[str], List[int]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    texts: List[str] = []
    page_numbers: List[int] = []

    for page_num, page_text in pages:
        for chunk in splitter.split_text(page_text):
            texts.append(chunk)
            page_numbers.append(page_num)

    return texts, page_numbers


def ingest_pdf(path: Path, kb: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, int]:
    source_name = path.name
    digest = file_hash(path)

    if manifest["files"].get(source_name, {}).get("hash") == digest:
        return {"skipped": 1, "added": 0}

    pages = extract_pdf_pages(path)
    if not pages:
        return {"skipped": 0, "added": 0}

    texts, page_numbers = chunk_pages(pages)
    if not texts:
        return {"skipped": 0, "added": 0}

    remove_chunks_for_source(kb, source_name)

    batch_size = 32
    all_embeddings: List[List[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        all_embeddings.extend(embed_texts(batch))

    added = add_chunks(
        kb,
        source=source_name,
        texts=texts,
        embeddings=all_embeddings,
        pages=page_numbers,
    )

    manifest["files"][source_name] = {
        "hash": digest,
        "chunks": added,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }

    return {"skipped": 0, "added": added}


def ingest_all_pdfs(pdf_dir: Path | None = None) -> Dict[str, int]:
    pdf_dir = pdf_dir or PDF_DIR
    pdf_dir.mkdir(parents=True, exist_ok=True)

    kb = load_knowledge_base()
    manifest = load_manifest()

    if kb.get("embedding_model") != EMBEDDING_MODEL:
        kb["chunks"] = []
        kb["embedding_model"] = EMBEDDING_MODEL
        manifest["files"] = {}

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    on_disk = {p.name for p in pdf_files}

    stats = {"processed": 0, "skipped": 0, "chunks_added": 0, "removed_files": 0}

    for stale in list(manifest["files"].keys()):
        if stale not in on_disk:
            remove_chunks_for_source(kb, stale)
            del manifest["files"][stale]
            stats["removed_files"] += 1

    for pdf_path in pdf_files:
        result = ingest_pdf(pdf_path, kb, manifest)
        stats["processed"] += 1
        stats["skipped"] += result["skipped"]
        stats["chunks_added"] += result["added"]

    save_knowledge_base(kb)
    save_manifest(manifest)
    return stats
