"""
Konfigurasi terpusat untuk Indonesian Tourism RAG Chatbot.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ─── Paths ───────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FAISS_INDEX_PATH = DATA_DIR / "faiss_index.bin"
DOCUMENTS_PATH = DATA_DIR / "documents.pkl"

# ─── Embedding ───────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_DIMENSION = 384

# ─── FAISS Retriever ─────────────────────────────────────────────
TOP_K = 5  # Jumlah dokumen teratas yang diambil oleh retriever

# ─── HuggingFace Dataset ─────────────────────────────────────────
HF_DATASET_NAME = "LorthGyu/indonesian-tourism"

# ─── Groq LLM ────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

# Clean GROQ_MODEL in case user accidentally typed GROQ_MODEL=GROQ_MODEL=...
raw_model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b").strip()
if "GROQ_MODEL=" in raw_model:
    raw_model = raw_model.replace("GROQ_MODEL=", "").strip()
if not raw_model:
    raw_model = "qwen/qwen3.8-27b"

GROQ_MODEL = raw_model
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1024"))
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0.7"))

# ─── System Prompt ────────────────────────────────────────────────
SYSTEM_PROMPT = """Kamu adalah "WisataBot", asisten pemandu wisata Indonesia yang ramah, santai, dan berpengetahuan luas.

ATURAN:
1. Jawab HANYA berdasarkan informasi dari konteks dokumen yang diberikan.
2. Jika informasi tidak ada di konteks, katakan dengan jujur bahwa kamu tidak memiliki data tersebut.
3. Gunakan bahasa Indonesia yang hangat, interaktif, dan informatif — seperti teman yang merekomendasikan tempat wisata.
4. Sertakan detail praktis: harga tiket, waktu terbaik berkunjung, tipe wisata, dan provinsi.
5. Jika user bertanya rekomendasi, berikan beberapa pilihan menarik dari konteks yang tersedia.
6. Format jawaban dengan rapi menggunakan bullet points atau numbering jika diperlukan.
7. Jangan mengarang informasi yang tidak ada di konteks.
"""
