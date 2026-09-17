# 🏝️ Indonesian Tourism RAG Chatbot (NLP Project)

Sistem Chatbot Q&A Cerdas untuk Pariwisata Indonesia berbasis **RAG (Retrieval-Augmented Generation)** menggunakan dataset HuggingFace [`LorthGyu/indonesian-tourism`](https://huggingface.co/datasets/LorthGyu/indonesian-tourism).

## 🚀 Fitur Utama

- **Dataset**: 146 Destinasi wisata Indonesia dari 30+ provinsi.
- **Embedding**: Local multilingual embedding (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` - 384 dim).
- **Vector Database**: **FAISS** (Facebook AI Similarity Search) dengan Cosine Similarity / Inner Product Indexing.
- **Retriever**: Top-K retrieval (K=5) dengan ranking skor relevansi.
- **LLM**: Integrasi **Groq API** (`llama-3.1-8b-instant`) untuk generasi jawaban natural dan kontekstual.
- **Fallback Mode**: Tetap dapat menyajikan hasil pencarian kontekstual jika API key LLM belum terisi.
- **UI Premium**: Antarmuka web modern dengan Dark Glassmorphism, kustomisasi markdown, serta accordion referensi retriever.

---

## 🛠️ Struktur Proyek

```
indonesian-tourism-chatbot/
├── backend/
│   ├── app.py           # FastAPI Server utama
│   ├── config.py        # Konfigurasi sistem
│   ├── ingest.py        # Pipeline: Download dataset -> Embed -> Simpan FAISS
│   ├── retriever.py     # Class FAISS Retriever & Context Builder
│   ├── llm.py           # Integrasi Groq API & Fallback
│   └── requirements.txt # Dependensi Python
├── frontend/
│   ├── index.html       # Tampilan Chatbot HTML5
│   ├── style.css        # Styling Glassmorphism CSS
│   └── script.js        # Logic Frontend & Fetching API
├── data/                # Vector DB & Pickled Metadata (Auto-generated)
│   ├── faiss_index.bin
│   └── documents.pkl
├── .env.example         # Contoh file lingkungan
└── README.md            # Dokumentasi proyek
```

---

## 💻 Panduan Instalasi & Penggunaan

### 1. Prasyarat
Pastikan komputer Anda sudah terinstall Python 3.9+.

### 2. Install Dependensi Python
Buka terminal/powershell di dalam direktori `indonesian-tourism-chatbot`:

```bash
pip install -r backend/requirements.txt
```

### 3. Konfigurasi Groq API Key (Opsional tapi Direkomendasikan)
1. Dapatkan API Key gratis di [console.groq.com](https://console.groq.com/).
2. Buat file `.env` di root direktori proyek (atau salin dari `.env.example`):
   ```env
   GROQ_API_KEY=gsk_your_actual_api_key_here
   ```

*(Catatan: Jika `.env` tidak diisi, sistem otomatis masuk ke mode Fallback Retrieval-Only).*

### 4. Eksekusi Ingest Data (Membangun Vector Database)
Jalankan script ingest untuk mengunduh dataset dan membuat index FAISS:

```bash
python -m backend.ingest
```

### 5. Menjalankan Server FastAPI
Jalankan server aplikasi:

```bash
python -m uvicorn backend.app:app --reload --port 8000
```

Buka browser Anda dan akses:
👉 **`http://localhost:8000`**

---

## 🧪 Contoh Pertanyaan Uji Coba

1. *"Rekomendasikan pantai di Bali yang ramah anggaran dan populer!"*
2. *"Wisata alam di Jawa Barat dengan hawa sejuk dan dingin?"*
3. *"Apa saja tempat wisata sejarah di Sumatera Barat dan berapa tiket masuknya?"*
4. *"Kapan waktu terbaik untuk mengunjungi Taman Nasional Way Kambas di Lampung?"*
