"""
FAISS Retriever untuk Data Tak Terstruktur (Unstructured Data).
Membaca langsung dari file data/scraped_tourism_corpus.txt → Vector Search FAISS.
"""
import re
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import (
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    TOP_K,
)
from backend.scraper import OUTPUT_TXT_FILE, run_scraper

# Pemetaan sinonim & akronim provinsi untuk query preprocessing
PROVINCE_SYNONYMS = {
    "jawatengah": "Jawa Tengah", "jateng": "Jawa Tengah", "jawa tengah": "Jawa Tengah",
    "jawatimur": "Jawa Timur", "jatim": "Jawa Timur", "jawa timur": "Jawa Timur",
    "jawabarat": "Jawa Barat", "jabar": "Jawa Barat", "jawa barat": "Jawa Barat",
    "jogja": "DI Yogyakarta", "yogyakarta": "DI Yogyakarta", "jogjakarta": "DI Yogyakarta", "diy": "DI Yogyakarta",
    "dki": "DKI Jakarta", "jakarta": "DKI Jakarta", "dki jakarta": "DKI Jakarta",
    "banten": "Banten",
    "aceh": "Aceh",
    "sumut": "Sumatera Utara", "sumatera utara": "Sumatera Utara",
    "sumbar": "Sumatera Barat", "sumatera barat": "Sumatera Barat",
    "sumsel": "Sumatera Selatan", "sumatera selatan": "Sumatera Selatan",
    "riau": "Riau", "kepri": "Kepulauan Riau", "jambi": "Jambi", "bengkulu": "Bengkulu", "lampung": "Lampung",
    "babel": "Kepulauan Bangka Belitung", "bali": "Bali",
    "ntb": "Nusa Tenggara Barat", "ntt": "Nusa Tenggara Timur",
    "kalbar": "Kalimantan Barat", "kalimantan barat": "Kalimantan Barat",
    "kaltim": "Kalimantan Timur", "kalimantan timur": "Kalimantan Timur",
    "kalsel": "Kalimantan Selatan", "kalteng": "Kalimantan Tengah", "kaltara": "Kalimantan Utara",
    "sulsel": "Sulawesi Selatan", "sulteng": "Sulawesi Tengah", "sulut": "Sulawesi Utara",
    "sultra": "Sulawesi Tenggara", "sulbar": "Sulawesi Barat", "gorontalo": "Gorontalo",
    "maluku": "Maluku", "malut": "Maluku Utara", "papua": "Papua",
    "papua barat": "Papua Barat", "papua barat daya": "Papua Barat Daya", "papua selatan": "Papua Selatan", "papua pegunungan": "Papua Pegunungan",
}


class FAISSRetriever:
    """Retriever untuk Dokumen Teks Tak Terstruktur dari file .txt mentah."""

    def __init__(self):
        self._model: Optional[SentenceTransformer] = None
        self._index: Optional[faiss.Index] = None
        self._documents: Optional[list[str]] = None

    def load(self):
        """Load model, FAISS index, dan korpus artikel teks mentah dari file .txt."""
        print("Loading embedding model...")
        self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print(f"Loading FAISS index dari {FAISS_INDEX_PATH}...")
        self._index = faiss.read_index(str(FAISS_INDEX_PATH))
        print(f"Index loaded: {self._index.ntotal} vectors")

        print(f"Membaca langsung korpus teks tak terstruktur dari {OUTPUT_TXT_FILE}...")
        if not OUTPUT_TXT_FILE.exists():
            print("File korpus teks .txt belum ada, menjalankan scraper...")
            run_scraper()

        with open(OUTPUT_TXT_FILE, "r", encoding="utf-8") as f:
            content = f.read()

        raw_blocks = content.split("--- DOKUMEN ARTIKEL WISATA ---")
        self._documents = []
        for block in raw_blocks:
            cleaned = block.replace("=== KORPUS TEKS TAK TERSTRUKTUR PARIWISATA INDONESIA ===", "").strip()
            if cleaned:
                self._documents.append(cleaned)

        print(f"Dokumen loaded: {len(self._documents)} artikel teks tak terstruktur (.txt)")

    @property
    def is_loaded(self) -> bool:
        return all([self._model, self._index, self._documents])

    def detect_province(self, query: str) -> Optional[str]:
        """Deteksi nama provinsi dalam query."""
        cleaned = query.lower().strip()
        sorted_keys = sorted(PROVINCE_SYNONYMS.keys(), key=len, reverse=True)
        for key in sorted_keys:
            if key in cleaned:
                return PROVINCE_SYNONYMS[key]
        return None

    def is_meta_query(self, query: str) -> bool:
        """Cek apakah query meminta daftar provinsi/statistik global."""
        cleaned = query.lower()
        patterns = [
            r"daftar.*provinsi", r"provinsi.*apa.*saja", r"provinsi.*yang.*ada",
            r"list.*provinsi", r"sebutkan.*provinsi", r"total.*provinsi",
            r"provinsi.*yang.*dimiliki", r"ada.*berapa.*provinsi"
        ]
        return any(re.search(p, cleaned) for p in patterns)

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        """Retrieval paragraf teks tak terstruktur paling relevan."""
        if not self.is_loaded:
            raise RuntimeError("Retriever belum di-load. Panggil .load() dulu.")

        target_province = self.detect_province(query)

        # 1. Meta Query
        if self.is_meta_query(query):
            meta_results = []
            seen_provs = set()
            for text in self._documents:
                for prov_name in PROVINCE_SYNONYMS.values():
                    if prov_name not in seen_provs and f"berlokasi di Provinsi {prov_name}" in text:
                        seen_provs.add(prov_name)
                        dest = text.split(" berlokasi di")[0].replace("Destinasi wisata ", "").strip()
                        meta_results.append({
                            "text": text,
                            "score": 1.0,
                            "destination": dest,
                            "province": prov_name,
                            "type": "Wisata",
                            "ticket_range": "-",
                            "best_time": "-",
                            "popularity": "-"
                        })
                        break
            return meta_results[:15]

        # 2. FAISS Vector Search
        query_embedding = self._model.encode([query], normalize_embeddings=True)
        query_embedding = np.array(query_embedding, dtype="float32")

        search_k = min(30, len(self._documents))
        scores, indices = self._index.search(query_embedding, search_k)

        retrieved_items = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self._documents):
                continue
            text = self._documents[idx]
            
            dest = text.split(" berlokasi di")[0].replace("Destinasi wisata ", "").strip() if " berlokasi di" in text else f"Artikel #{idx+1}"
            prov = target_province if target_province else "Indonesia"
            if " berlokasi di Provinsi " in text:
                try:
                    prov = text.split(" berlokasi di Provinsi ")[1].split(".")[0].strip()
                except IndexError:
                    pass

            retrieved_items.append({
                "text": text,
                "score": float(score),
                "destination": dest,
                "province": prov,
                "type": "Artikel Teks Wisata",
                "ticket_range": "Sesuai Artikel",
                "best_time": "Sesuai Artikel",
                "popularity": "Rekomendasi"
            })

        # 3. Filtering jika provinsi spesifik diminta
        if target_province:
            province_matches = [
                item for item in retrieved_items 
                if target_province.lower() in item["text"].lower()
            ]
            
            if len(province_matches) < top_k:
                for text in self._documents:
                    if target_province.lower() in text.lower():
                        dest = text.split(" berlokasi di")[0].replace("Destinasi wisata ", "").strip() if " berlokasi di" in text else "Destinasi"
                        if not any(item["text"] == text for item in province_matches):
                            province_matches.append({
                                "text": text,
                                "score": 0.90,
                                "destination": dest,
                                "province": target_province,
                                "type": "Artikel Teks Wisata",
                                "ticket_range": "Sesuai Artikel",
                                "best_time": "Sesuai Artikel",
                                "popularity": "Rekomendasi"
                            })

            other_matches = [
                item for item in retrieved_items 
                if target_province.lower() not in item["text"].lower()
            ]
            return (province_matches + other_matches)[:top_k]

        return retrieved_items[:top_k]

    def build_context(self, results: list[dict]) -> str:
        """Bangun string konteks paragraf teks mentah untuk LLM."""
        context_parts = []
        for i, item in enumerate(results, 1):
            context_parts.append(
                f"--- DOKUMEN TEKS {i} (Nilai Vektor: {item['score']:.3f}) ---\n"
                f"{item['text']}\n"
            )
        return "\n".join(context_parts)
