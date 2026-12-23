import json
import re
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from backend.config import (
    DATA_DIR,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
)
from backend.scraper import OUTPUT_TXT_FILE, run_scraper

CHUNKS_META_PATH = DATA_DIR / "chunks_metadata.json"


def load_raw_documents(txt_file_path: Path) -> list[str]:
    """Membaca file .txt mentah dan memisahkannya per blok artikel."""
    if not txt_file_path.exists():
        print(f"File '{txt_file_path}' belum ditemukan. Menjalankan web scraper...")
        run_scraper()

    content = txt_file_path.read_text(encoding="utf-8")
    raw_blocks = content.split("--- DOKUMEN ARTIKEL WISATA ---")
    docs = []
    for block in raw_blocks:
        cleaned = block.replace("=== KORPUS TEKS TAK TERSTRUKTUR PARIWISATA INDONESIA ===", "").strip()
        if cleaned:
            docs.append(cleaned)
    return docs


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[str]:
    """
    Strategi chunking:
    1. Pecah teks berdasarkan batas paragraf/kalimat agar tidak memotong kata.
    2. Gabungkan hingga mendekati `chunk_size`.
    3. Bawa tail `chunk_overlap` karakter ke chunk berikutnya agar konteks lintas batas terjaga.
    """
    units = [u.strip() for u in re.split(r"(?<=[.!?])\s+|\n\n+", text) if u.strip()]
    if not units:
        return [text]

    chunks: list[str] = []
    current = ""

    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            # Mulai chunk baru dengan overlap di batas kata terdekat
            if tail and " " in tail:
                tail = tail.split(" ", 1)[1]
            current = f"{tail} {unit}".strip() if tail else unit
        else:
            # Fallback jika satu kalimat sendiri lebih panjang dari chunk_size
            start = 0
            step = max(1, chunk_size - chunk_overlap)
            while start < len(unit):
                chunks.append(unit[start : start + chunk_size].strip())
                start += step

    if current:
        chunks.append(current)

    return chunks


def build_chunk_records(docs: list[str], chunk_size: int = 500, chunk_overlap: int = 80) -> list[dict]:
    records = []
    for doc_idx, doc_text in enumerate(docs):
        doc_chunks = chunk_text_with_overlap(doc_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_idx, chunk_str in enumerate(doc_chunks):
            records.append(
                {
                    "doc_id": doc_idx,
                    "chunk_id": chunk_idx,
                    "total_chunks_in_doc": len(doc_chunks),
                    "text": chunk_str,
                }
            )
    return records


def ingest(chunk_size: int = 500, chunk_overlap: int = 80):
    print("=" * 65)
    print("Indonesian Tourism RAG — Ingest + Chunking Pipeline")
    print("=" * 65)

    # 1. Load dokumen mentah
    raw_docs = load_raw_documents(OUTPUT_TXT_FILE)
    print(f"[1/4] Memuat {len(raw_docs)} dokumen mentah.")

    # 2. Chunking dengan overlap
    chunk_records = build_chunk_records(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunk_texts = [r["text"] for r in chunk_records]
    print(f"[2/4] Chunking selesai: {len(chunk_texts)} chunks (size={chunk_size}, overlap={chunk_overlap}).")

    # 3. Embedding
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(
        chunk_texts,
        show_progress_bar=True,
        normalize_embeddings=True,
        batch_size=32,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    dim = embeddings.shape[1] if embeddings.ndim == 2 else EMBEDDING_DIMENSION

    # 4. Build & simpan FAISS index + metadata chunk
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    CHUNKS_META_PATH.write_text(json.dumps(chunk_records, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[3/4] FAISS index tersimpan: {FAISS_INDEX_PATH} ({index.ntotal} vectors)")
    print(f"[4/4] Metadata chunk tersimpan: {CHUNKS_META_PATH}")


if __name__ == "__main__":
    ingest()