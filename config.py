from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PDF_DIR = DATA_DIR / "pdfs"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
MANIFEST_PATH = DATA_DIR / "manifest.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

GROQ_CHAT_MODEL = "llama-3.3-70b-versatile"
EMBEDDING_MODEL = "text-embedding-3-small"
