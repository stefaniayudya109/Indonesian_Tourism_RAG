"""
Unstructured Ingest Pipeline:
Membaca file teks mentah (scraped_tourism_corpus.txt) → Embedding → Build FAISS index.

Jalankan script ini dengan:
    python -m backend.ingest
"""
import sys
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from backend.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION,
    DATA_DIR,
    FAISS_INDEX_PATH,
)
from backend.scraper import OUTPUT_TXT_FILE, run_scraper


def load_unstructured_corpus_from_txt(txt_file_path: Path) -> list[str]:
    """Membaca file .txt mentah tak terstruktur secara langsung."""
    if not txt_file_path.exists():
        print(f"File '{txt_file_path}' belum ditemukan. Menjalankan web scraper...")
        run_scraper()

    with open(txt_file_path, "r", encoding="utf-8") as f:
        content = f.read()

    raw_blocks = content.split("--- DOKUMEN ARTIKEL WISATA ---")
    paragraphs = []
    for block in raw_blocks:
        cleaned = block.replace("=== KORPUS TEKS TAK TERSTRUKTUR PARIWISATA INDONESIA ===", "").strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def ingest():
    """Pipeline utama: Baca file .txt mentah → Embedding → FAISS Index."""
    print("=" * 65)
    print("Indonesian Tourism RAG — Ingest Pipeline dari File .txt Mentah")
    print("=" * 65)

    # 1. Baca Korpus Teks dari file .txt mentah
    print(f"\n[1/3] Membaca file korpus teks tak terstruktur dari:\n  {OUTPUT_TXT_FILE}")
    unstructured_texts = load_unstructured_corpus_from_txt(OUTPUT_TXT_FILE)
    print(f"Berhasil memuat {len(unstructured_texts)} artikel teks tak terstruktur.")

    # 2. Generate Embeddings
    print(f"\n[2/3] Memuat embedding model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(f"   Generating embeddings untuk {len(unstructured_texts)} paragraf teks...")
    embeddings = model.encode(
        unstructured_texts,
        show_progress_bar=True,
        normalize_embeddings=True,
        batch_size=32,
    )
    embeddings = np.array(embeddings, dtype="float32")
    print(f"Matrix embedding terbentuk: {embeddings.shape}")

    # 3. Build & Save FAISS Index
    print(f"\n[3/3] Membangun & menyimpan FAISS index ke {FAISS_INDEX_PATH}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(EMBEDDING_DIMENSION)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    print("\n" + "=" * 65)
    print("Ingest selesai! Vector DB dibangun murni dari file .txt mentah.")
    print(f"File Teks Mentah : {OUTPUT_TXT_FILE}")
    print(f"FAISS Index File : {FAISS_INDEX_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    ingest()
