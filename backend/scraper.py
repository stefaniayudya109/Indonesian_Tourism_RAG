"""
Web Scraper & Data Extractor:
Mengambil data wisata dari HuggingFace Datasets API dan menyimpannya menjadi 
SATU FILE TEKS MENTAH TAK TERSTRUKTUR (scraped_tourism_corpus.txt).

Jalankan script ini dengan:
    python -m backend.scraper
"""
import sys
import json
import urllib.request
from pathlib import Path

# Reconfigure stdout for Windows console UTF-8 support
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_TXT_FILE = DATA_DIR / "scraped_tourism_corpus.txt"
HF_DATASET_NAME = "LorthGyu/indonesian-tourism"


def fetch_dataset_rows(dataset_name: str) -> list[dict]:
    """Mengambil data mentah dari HuggingFace Datasets Server API."""
    rows = []
    splits = ["train", "validation"]
    
    for split in splits:
        offset = 0
        limit = 100
        while True:
            url = f"https://datasets-server.huggingface.co/rows?dataset={dataset_name}&config=default&split={split}&offset={offset}&limit={limit}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    fetched_rows = [item["row"] for item in data.get("rows", [])]
                    if not fetched_rows:
                        break
                    rows.extend(fetched_rows)
                    offset += len(fetched_rows)
                    if offset >= data.get("num_rows_total", 0):
                        break
            except Exception as e:
                print(f"   [Warning] Error saat mengunduh split '{split}' offset {offset}: {e}")
                break
    return rows


def format_unstructured_article(row: dict) -> str:
    """
    Mengubah entitas wisata menjadi Paragraf Artikel Teks Bebas (Unstructured Text).
    Hanya menggunakan prosa alami tanpa sintaks kunci tabel/JSON.
    """
    dest = row['destination']
    prov = row['province']
    wtype = row['type']
    pop = row['popularity']
    best = row['best_time']
    ticket = row['ticket_range']
    desc = row['description']

    return (
        f"Destinasi wisata {dest} berlokasi di Provinsi {prov}. "
        f"Kawasan ini merupakan salah satu tujuan wisata kategori {wtype} dengan tingkat popularitas {pop}. "
        f"Waktu terbaik untuk berkunjung adalah pada {best} dengan estimasi harga tiket {ticket}. "
        f"{desc}"
    )


def run_scraper():
    """Jalankan scraper dan simpan file .txt besar."""
    print("=" * 65)
    print("Web Scraper — Ekstraksi Korpus Teks Tak Terstruktur Wisata Indonesia")
    print("=" * 65)

    print(f"\n[1/3] Menghubungi API HuggingFace '{HF_DATASET_NAME}'...")
    raw_rows = fetch_dataset_rows(HF_DATASET_NAME)
    print(f"Berhasil mengekstrak {len(raw_rows)} entitas wisata dari web.")

    # Deduplikasi destinasi
    unique_articles = []
    seen = set()
    for row in raw_rows:
        dest_name = row['destination'].strip().lower()
        if dest_name not in seen:
            seen.add(dest_name)
            article = format_unstructured_article(row)
            unique_articles.append(article)

    print(f"\n[2/3] Menggabungkan {len(unique_articles)} artikel menjadi satu korpus teks besar...")
    
    # Format isi file .txt besar
    corpus_content = "=== KORPUS TEKS TAK TERSTRUKTUR PARIWISATA INDONESIA ===\n\n"
    corpus_content += "\n\n--- DOKUMEN ARTIKEL WISATA ---\n\n".join(unique_articles)

    # 3. Simpan ke file .txt besar
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_TXT_FILE, "w", encoding="utf-8") as f:
        f.write(corpus_content)

    print(f"\n[3/3] Berhasil menyimpan file teks mentah tak terstruktur ke:\n{OUTPUT_TXT_FILE}")
    print(f"Ukuran File: {OUTPUT_TXT_FILE.stat().st_size / 1024:.2f} KB")
    print("\n" + "=" * 65)
    print("Web Scraping selesai! File .txt siap diolah oleh Ingest & Vector DB.")
    print("=" * 65)


if __name__ == "__main__":
    run_scraper()
