# Grandview Pinnacle Hotel — RAG Chatbot

A Retrieval-Augmented Generation chatbot that lets hotel guests ask questions about the property and receive accurate, context-grounded answers from a concierge-style AI assistant powered by Google Gemini.

---

## Quick Start (5 Steps)

### 1 — Prerequisites

- Python 3.9 or higher
- A free Gemini API key — get one at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

### 2 — Install Dependencies

```bash
pip install -r requirements.txt
```

### 3 — Set Your API Key

```bash
cp .env.example .env
```

Open `.env` and replace `your_gemini_api_key_here` with your actual Gemini API key.

### 4 — Add Your Hotel Document

Place your `.docx` hotel guide in the `data/` folder. The filename must match `DOCX_PATH` in `loader.py`:

```
data/Grandview_Pinnacle_Hotel_Guide.docx
```

> **Note:** Multiple `.docx` files can live in `data/`, but only the file referenced in `DOCX_PATH` is indexed automatically. To use a different file, update `DOCX_PATH` in `loader.py`.

### 5 — Run the App

```bash
python app.py
```

Then open your browser at [http://localhost:5000](http://localhost:5000).

---

## Project Structure

```
hotel_rag/
├── app.py                  ← Flask server, LLM pipeline, /chat endpoint
├── loader.py               ← Document extraction, chunking, embeddings, FAISS store
├── requirements.txt        ← Python dependencies
├── .env.example            ← Environment variable template
├── README.md               ← This file
├── data/                   ← Place your .docx hotel guide here
│   └── Grandview_Pinnacle_Hotel_Guide.docx
└── templates/
    └── index.html          ← Full single-page chat UI (HTML/CSS/JS)
```

---

## How It Works

1. **Document extraction** — At startup, `loader.py` reads all paragraphs and table cells from your `.docx` file using `python-docx`.
2. **Chunking** — The raw text is split into overlapping 500-character chunks via LangChain's `RecursiveCharacterTextSplitter`.
3. **Embedding** — Each chunk is embedded with Google's `gemini-embedding-001` model and stored in an in-memory FAISS vector index (built once per process, never persisted to disk).
4. **Retrieval** — When a user sends a message, the top-4 most semantically similar chunks are retrieved from FAISS and injected into the LLM prompt as context.
5. **LLM response** — `gemini-2.5-flash` receives the context, the full multi-turn chat history (sent by the browser on every request), and the new user message, then returns a grounded, concierge-style reply.

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `EnvironmentError: GEMINI_API_KEY is not set` | `.env` file missing or key not filled in | Run `cp .env.example .env` and add your real API key |
| `FileNotFoundError` on startup | `.docx` file not found in `data/` | Ensure your file is placed in `data/` and its name matches `DOCX_PATH` in `loader.py` |
| `ModuleNotFoundError` | Dependencies not installed | Run `pip install -r requirements.txt` |
| `ResourceExhausted` / 429 error | Gemini free-tier rate limit hit | Wait a minute and retry; consider reducing `k` in `retrieve()` to lower embedding calls |
