# MCP PDF RAG (Gemini + ChromaDB)

Project ini membuat MCP server untuk mencari informasi dari banyak file PDF.
- Chunking dilakukan di Python.
- Embedding menggunakan Gemini model `gemini-embedding-2` (koleksi utama), dan opsional `gemini-embedding-001` di koleksi terpisah.
- Vector store memakai ChromaDB lokal.
- MCP tool menyediakan semantic search untuk Copilot Chat.

## Ringkas Fitur
- Ingest banyak PDF dari folder lokal.
- Simpan embedding ke database lokal.
- Tool MCP: `search_pdfs` (koleksi utama), `search_pdfs_e1`, `search_pdfs_e2`.

## Prasyarat
- Python 3.10+ (disarankan 3.11+)
- API key Gemini

## Setup
1) Buat virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependency:

```bash
pip install -r requirements.txt
```

3) Siapkan API key.
- Buat file environment baru di root project.
- Ambil contoh dari .env.example dan isi `GEMINI_API_KEY`.

## Ingest PDF
1) Taruh semua PDF di folder `data/pdfs`.
2) Jalankan ingest:

```bash
python -m rag_pdf.ingest --reset
```

Untuk melanjutkan tanpa mengulang PDF yang sudah selesai, gunakan:

```bash
python -m rag_pdf.ingest --resume
```

Untuk embedding-1 pada file tertentu (koleksi terpisah):

```bash
python -m rag_pdf.ingest \
  --collection pdf_chunks_e1 \
  --embed-model gemini-embedding-001 \
  --state-file data/ingest_state_e1.json \
  --resume \
  --only-file "ESP32-S3 Technical Reference Manual Version 1.7.pdf"
```

Catatan:
- `--reset` akan menghapus koleksi lama sebelum indexing ulang.
- `--resume` menyimpan status ke `data/ingest_state.json` agar PDF yang sudah selesai tidak diulang.

## Menjalankan MCP Server
Untuk tes manual:

```bash
python -m rag_pdf.mcp_server
```

Untuk penggunaan Copilot Chat, server biasanya dijalankan oleh VS Code melalui konfigurasi MCP.

## Registrasi MCP di Workspace Pemakai
Karena Anda ingin MCP dipakai di workspace lain, buat file MCP config di workspace target (bukan di project ini).
Contoh isi file konfigurasi:

```json
{
  "mcpServers": {
    "pdf-rag": {
      "command": "/home/me/projects/MCP/RAG/.venv/bin/python",
      "args": ["-m", "rag_pdf.mcp_server"]
    }
  }
}
```

Catatan penting:
- Ganti path `command` dengan path Python venv di mesin Anda.
- Jika Anda tidak ingin pakai venv, pastikan dependency sudah terpasang di Python system.
- API key dibaca dari file environment di project ini.

## Cara Pakai di Copilot Chat
Contoh prompt:
- "Cari ringkasan tentang topik X dari PDF saya"
- "Apa isi bagian Y di dokumen Z?"

Copilot Chat akan memanggil tool `search_pdfs` untuk mengambil konteks.
Jika memakai dua koleksi, gunakan `search_pdfs_e1` atau `search_pdfs_e2`.

## Konfigurasi Opsional (Environment Variables)
- `RAG_PDF_DIR`: lokasi folder PDF (default: data/pdfs)
- `RAG_CHROMA_DIR`: lokasi database Chroma (default: data/chroma)
- `RAG_COLLECTION`: nama koleksi default (default: pdf_chunks)
- `RAG_COLLECTION_E1`: nama koleksi embedding-1 (default: pdf_chunks_e1)
- `RAG_COLLECTION_E2`: nama koleksi embedding-2 (default: pdf_chunks)
- `RAG_CHUNK_SIZE`: ukuran chunk (default: 1200 chars)
- `RAG_CHUNK_OVERLAP`: overlap chunk (default: 200 chars)
- `RAG_TOP_K`: default top-k (default: 5)
- `RAG_SCORE_THRESHOLD`: default ambang skor (default: 0.2)
- `RAG_EMBED_BATCH_SIZE`: batch size embedding (default: 16)
- `RAG_EMBED_RPM`: batas request embedding per menit (default: 0 = no throttle)
- `RAG_STATE_FILE`: lokasi file status ingest (default: data/ingest_state.json)
- `GEMINI_API_VERSION`: versi API (default: v1)
- `GEMINI_EMBED_MODEL`: model embedding default (default: gemini-embedding-2)
- `RAG_EMBED_MODEL_E1`: model embedding-1 (default: gemini-embedding-001)
- `RAG_EMBED_MODEL_E2`: model embedding-2 (default: gemini-embedding-2)

## Troubleshooting Singkat
- Pastikan `GEMINI_API_KEY` valid.
- Jika hasil kosong, coba turunkan `RAG_SCORE_THRESHOLD`.
- Jika PDF besar, jalankan ulang ingest dengan batch size lebih kecil.
