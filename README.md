# Teman Jalan - Pariwisata Indonesia

Aplikasi web berbasis **Retrieval-Augmented Generation (RAG)** menggunakan FastAPI, Sentence-Transformers, dan FAISS untuk pencarian destinasi, tanya jawab (**Q&A**), serta ringkasan (**Summarize**) pariwisata Indonesia berdasarkan korpus dataset `LorthGyu/indonesian-tourism`.

---

## Fitur Utama
- **Chunking & Metadata:** Pemecahan korpus wisata berbasis batas kalimat/paragraf dengan *overlap* (`chunk_size=500`, `chunk_overlap=80`) yang menghasilkan **497 chunks** beserta metadata `doc_id` dan `chunk_id`.
- **Semantic Search (FAISS):** Menggunakan model multilingual `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` dengan indeks `FAISS IndexFlatIP`.
- **Mode Q&A & Summarize:** Mendukung mode otomatis, tanya jawab terstruktur, dan ringkasan ekstraktif berpoin lengkap dengan sitasi `[Doc X | Chunk Y]`.
- **Fallback Mechanism:** Tetap dapat memberikan jawaban dan ringkasan secara ekstraktif meskipun API key LLM tidak aktif.
- **Antarmuka Web:** Desain bergaya kartu pencarian (mode tabs, *quick chips*, kartu hasil RAG, dan grid referensi chunk dengan skor kemiripan).

---

## Struktur Proyek
```text
Indonesian_Tourism_RAG/
├── backend/
│   ├── app.py          # Server FastAPI & endpoint /api/chat
│   ├── ingest.py       # Pipeline chunking, embedding, dan indexing FAISS
│   ├── llm.py          # Integrasi generator & fallback ekstraktif
│   └── retriever.py    # Logika retrieval & re-ranking konteks
├── data/
│   ├── chunks_metadata.json
│   └── faiss_index.bin
├── frontend/
│   ├── index.html
│   ├── script.js
│   └── style.css
├── .gitignore
└── README.md
```

---

## Cara Menjalankan Secara Lokal

1. **Aktifkan virtual environment & install dependensi**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **(Opsional) Jalankan ulang proses ingest & indexing**
   ```powershell
   python backend/ingest.py
   ```

3. **Jalankan server FastAPI**
   ```powershell
   uvicorn backend.app:app --reload
   ```

4. **Akses di browser**
   Buka `http://127.0.0.1:8000`

---

## Contoh Endpoint API
`POST /api/chat`
```json
{
  "query": "Ringkas wisata di Bali",
  "mode": "summarize"
}
```
Respons berisi jawaban/ringkasan RAG beserta daftar `sources` (`doc_id`, `chunk_id`, `score`, dan cuplikan teks).