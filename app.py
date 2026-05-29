"""Streamlit RAG demo — PDF Q&A powered by Groq."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from config import KNOWLEDGE_BASE_PATH, MANIFEST_PATH, PDF_DIR
from rag.chain import ask
from rag.ingest import ingest_all_pdfs
from rag.store import chunk_count, list_sources, load_knowledge_base, load_manifest

load_dotenv()

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.25rem; }
    .sub-title { color: #6b7280; margin-bottom: 1.5rem; }
  </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">📚 PDF RAG Chatbot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">College demo — ask questions from your uploaded PDFs (Groq + JSON storage)</p>',
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("Settings")

    groq_key = st.text_input(
        "Groq API Key (chat)",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        help="Get a free key at https://console.groq.com",
    )
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    openai_key = st.text_input(
        "OpenAI API Key (embeddings)",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Used for text-embedding-3-small — https://platform.openai.com/api-keys",
    )
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    st.divider()
    st.header("Documents")

    uploaded = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded:
        PDF_DIR.mkdir(parents=True, exist_ok=True)
        for file in uploaded:
            dest = PDF_DIR / file.name
            dest.write_bytes(file.getvalue())
        st.success(f"Saved {len(uploaded)} file(s) to data/pdfs/")

    if st.button("Build / Refresh Index", type="primary", use_container_width=True):
        if not os.getenv("OPENAI_API_KEY"):
            st.error("Add your OpenAI API key first (used for embeddings).")
        else:
            with st.spinner("Reading PDFs and building index via OpenAI embeddings..."):
                try:
                    stats = ingest_all_pdfs()
                    st.success(
                        f"Done — processed: {stats['processed']}, "
                        f"skipped (unchanged): {stats['skipped']}, "
                        f"new chunks: {stats['chunks_added']}, "
                        f"removed files: {stats['removed_files']}"
                    )
                except Exception as exc:
                    st.error(f"Ingest failed: {exc}")

    st.divider()
    st.subheader("Index status")

    kb = load_knowledge_base()
    manifest = load_manifest()
    st.metric("Chunks in index", chunk_count(kb))
    st.metric("PDF files tracked", len(manifest.get("files", {})))

    sources = list_sources(kb)
    if sources:
        st.caption("Indexed files:")
        for name in sources:
            st.write(f"• {name}")
    else:
        st.caption("No PDFs indexed yet.")

    with st.expander("Storage paths"):
        st.code(str(PDF_DIR), language=None)
        st.code(str(KNOWLEDGE_BASE_PATH), language=None)
        st.code(str(MANIFEST_PATH), language=None)

# --- Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources used"):
                for src in message["sources"]:
                    st.markdown(
                        f"**{src['source']}** (page {src['page']}) — "
                        f"score: {src['score']}"
                    )
                    st.caption(src["preview"])

if prompt := st.chat_input("Ask a question about your PDFs..."):
    if not os.getenv("GROQ_API_KEY"):
        st.warning("Enter your Groq API key in the sidebar (for chat).")
        st.stop()
    if not os.getenv("OPENAI_API_KEY"):
        st.warning("Enter your OpenAI API key in the sidebar (for search embeddings).")
        st.stop()

    if chunk_count(load_knowledge_base()) == 0:
        st.warning("Upload PDFs and build the index before chatting.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                result = ask(prompt)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("Sources used"):
                        for src in result["sources"]:
                            st.markdown(
                                f"**{src['source']}** (page {src['page']}) — "
                                f"score: {src['score']}"
                            )
                            st.caption(src["preview"])
            except Exception as exc:
                result = {
                    "answer": f"Sorry, something went wrong: {exc}",
                    "sources": [],
                }
                st.error(result["answer"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
        }
    )

if not st.session_state.messages:
    st.info(
        "1. Add Groq + OpenAI API keys in the sidebar\n"
        "2. Upload PDF files\n"
        "3. Click **Build / Refresh Index**\n"
        "4. Ask questions here"
    )
