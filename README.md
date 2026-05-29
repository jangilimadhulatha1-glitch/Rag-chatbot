# PDF RAG Chatbot (College Demo)

A simple **Retrieval-Augmented Generation (RAG)** web app that lets you upload PDFs and ask questions about them. Built for a student demo project using **Streamlit**, **Groq** (free tier), and **JSON file storage** (no database).

## Features

- Upload multiple PDF documents
- Automatic re-ingest when files change (hash-based)
- JSON knowledge base (`data/knowledge_base.json`)
- Chat UI with source citations (file + page)
- Runs on **localhost** only

## Quick start

1. Get a free API key: [Groq Console](https://console.groq.com)

2. Create `.env` in the project folder:

```env
GROQ_API_KEY=your_groq_key_here
OPENAI_API_KEY=your_openai_key_here
```

3. Run the app (uses your existing Python environment):

```bash
cd Rag-chatbot
streamlit run app.py
```

4. In the browser:
   - Paste API key in sidebar (or use `.env`)
   - Upload PDFs
   - Click **Build / Refresh Index**
   - Ask questions in the chat

## Project structure

```
Rag-chatbot/
├── app.py                 # Streamlit UI
├── config.py              # Settings
├── rag/
│   ├── ingest.py          # PDF → chunks → embeddings
│   ├── store.py           # JSON vector store
│   ├── embeddings.py      # Groq embeddings API
│   └── chain.py           # RAG Q&A with Groq LLM
└── data/
    ├── pdfs/              # Uploaded PDFs
    ├── knowledge_base.json
    └── manifest.json      # File hashes for re-ingest
```

## How re-ingest works

Each PDF is hashed (SHA-256). If you replace a file or upload a new version, click **Build / Refresh Index** — only changed files are re-processed. Deleted PDFs are removed from the index.

## Models used

| Purpose    | Provider | Model                      |
|-----------|----------|----------------------------|
| Chat      | Groq     | `llama-3.3-70b-versatile`  |
| Embeddings| OpenAI   | `text-embedding-3-small`   |

Change models in `config.py`. OpenAI new accounts often include free credits for testing embeddings.

## Notes for presentation

- Answers are grounded in uploaded PDFs only
- Expand **Sources used** to show which page matched
- `data/knowledge_base.json` stores all chunks + embeddings (good for explaining RAG in a report)
