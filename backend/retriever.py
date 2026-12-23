import json
import re
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from backend.config import DATA_DIR, EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, TOP_K
from backend.ingest import CHUNKS_META_PATH, build_chunk_records, load_raw_documents
from backend.scraper import OUTPUT_TXT_FILE

PROVINCE_SYNONYMS = {
    "jawatengah": "Jawa Tengah", "jateng": "Jawa Tengah", "jawa tengah": "Jawa Tengah",
    "jawatimur": "Jawa Timur", "jatim": "Jawa Timur", "jawa timur": "Jawa Timur",
    "jawabarat": "Jawa Barat", "jabar": "Jawa Barat", "jawa barat": "Jawa Barat",
    "jogja": "DI Yogyakarta", "yogyakarta": "DI Yogyakarta", "jogjakarta": "DI Yogyakarta", "diy": "DI Yogyakarta",
    "dki": "DKI Jakarta", "jakarta": "DKI Jakarta", "dki jakarta": "DKI Jakarta",
    "banten": "Banten", "aceh": "Aceh", "sumut": "Sumatera Utara", "sumatera utara": "Sumatera Utara",
    "sumbar": "Sumatera Barat", "sumatera barat": "Sumatera Barat", "sumsel": "Sumatera Selatan",
    "sumatera selatan": "Sumatera Selatan", "riau": "Riau", "kepri": "Kepulauan Riau", "jambi": "Jambi",
    "bengkulu": "Bengkulu", "lampung": "Lampung", "babel": "Kepulauan Bangka Belitung", "bali": "Bali",
    "ntb": "Nusa Tenggara Barat", "ntt": "Nusa Tenggara Timur", "kalbar": "Kalimantan Barat",
    "kalimantan barat": "Kalimantan Barat", "kaltim": "Kalimantan Timur", "kalimantan timur": "Kalimantan Timur",
    "kalsel": "Kalimantan Selatan", "kalteng": "Kalimantan Tengah", "kaltara": "Kalimantan Utara",
    "sulsel": "Sulawesi Selatan", "sulteng": "Sulawesi Tengah", "sulut": "Sulawesi Utara",
    "sultra": "Sulawesi Tenggara", "sulbar": "Sulawesi Barat", "gorontalo": "Gorontalo",
    "maluku": "Maluku", "malut": "Maluku Utara", "papua": "Papua",
    "papua barat": "Papua Barat", "papua barat daya": "Papua Barat Daya",
    "papua selatan": "Papua Selatan", "papua pegunungan": "Papua Pegunungan",
}


class FAISSRetriever:
    def __init__(self):
        self._model: Optional[SentenceTransformer] = None
        self._index: Optional[faiss.Index] = None
        self._chunks: Optional[list[dict]] = None

    def load(self):
        self._model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self._index = faiss.read_index(str(FAISS_INDEX_PATH))

        if CHUNKS_META_PATH.exists():
            self._chunks = json.loads(CHUNKS_META_PATH.read_text(encoding="utf-8"))
        else:
            raw_docs = load_raw_documents(OUTPUT_TXT_FILE)
            self._chunks = build_chunk_records(raw_docs)

        if self._index.ntotal != len(self._chunks):
            print(
                f"[WARN] Jumlah vektor FAISS ({self._index.ntotal}) != jumlah chunks ({len(self._chunks)}). "
                "Disarankan jalankan ulang: python -m backend.ingest"
            )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._index is not None and self._chunks is not None

    def detect_province(self, query: str) -> Optional[str]:
        cleaned = query.lower().strip()
        for key in sorted(PROVINCE_SYNONYMS.keys(), key=len, reverse=True):
            if key in cleaned:
                return PROVINCE_SYNONYMS[key]
        return None

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        if not self.is_loaded:
            raise RuntimeError("Retriever belum di-load. Panggil .load() dulu.")

        target_province = self.detect_province(query)
        q_emb = np.asarray(self._model.encode([query], normalize_embeddings=True), dtype="float32")

        search_k = min(30, len(self._chunks))
        scores, indices = self._index.search(q_emb, search_k)

        items = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._chunks):
                continue
            rec = self._chunks[idx]
            text = rec["text"]
            prov = target_province or "Indonesia"
            if " berlokasi di Provinsi " in text:
                prov = text.split(" berlokasi di Provinsi ")[1].split(".")[0].strip()

            items.append(
                {
                    "text": text,
                    "score": float(score),
                    "doc_id": rec["doc_id"],
                    "chunk_id": rec["chunk_id"],
                    "province": prov,
                }
            )

        if target_province:
            matched = [x for x in items if target_province.lower() in x["text"].lower()]
            others = [x for x in items if target_province.lower() not in x["text"].lower()]
            return (matched + others)[:top_k]

        return items[:top_k]

    def build_context(self, results: list[dict]) -> str:
        parts = []
        for i, item in enumerate(results, 1):
            parts.append(
                f"[Doc {item['doc_id']} | Chunk {item['chunk_id']} | Score {item['score']:.3f}]\n{item['text']}"
            )
        return "\n\n".join(parts)

    @staticmethod
    def extractive_summary_fallback(results: list[dict], max_sentences: int = 4) -> str:
        """Fallback ringkasan berbasis chunk terambil jika LLM API tidak tersedia."""
        sentences = []
        for item in results:
            for s in re.split(r"(?<=[.!?])\s+", item["text"].strip()):
                s = s.strip()
                if len(s) > 25 and s not in sentences:
                    sentences.append(s)
                if len(sentences) >= max_sentences:
                    break
            if len(sentences) >= max_sentences:
                break
        return " ".join(sentences)