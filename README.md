# 🤖 Advanced RAG-Based PDF Chatbot Using Grok API

A production-ready, modular **PDF Question Answering Chatbot** built with **Python**, **LangChain**, **Streamlit**, **FAISS**, **Hugging Face Sentence Transformers**, and **xAI Grok API** via its OpenAI-compatible interface (`https://api.x.ai/v1`).

---

## ✨ Features

### Core RAG & Document Processing
- **Multi-PDF Upload & Validation**: Upload single or multiple PDF files with size, extension, and `%PDF-` signature validation.
- **Document Ingestion Pipeline**: Extracts text and page metadata via `PyPDFLoader`, splits text with `RecursiveCharacterTextSplitter` (configurable `chunk_size` & `chunk_overlap`), embeds with `sentence-transformers/all-MiniLM-L6-v2`, and stores vectors locally in **FAISS**.
- **Duplicate PDF Detection**: Uses SHA-256 hashing (`vectorstore/manifest.json`) so identical PDFs are never indexed twice.
- **Persistent Vector Store**: Automatically loads your saved FAISS index and document manifest across restarts, with per-document removal support.

### Advanced RAG Capabilities
- **Hybrid Search (FAISS + BM25)**: Combines dense semantic vector search (FAISS) with sparse lexical matching (`rank-bm25`) using Reciprocal Rank Fusion (RRF).
- **Optional Cross-Encoder Reranking**: Toggle `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking for higher retrieval precision.
- **Metadata Filtering**: Filter retrieval across specific uploaded PDFs.
- **Conversation-Aware Follow-Ups**: Rewrites follow-up questions using recent chat history before retrieval.
- **Source Citations & Similarity Scores**: Displays exact PDF filenames, page numbers, similarity percentages, retrieval method, and source excerpts under every answer.

### Bilingual Chat & Security
- **English & Hindi Support**: Ask questions in English or Hindi (Devanagari) and receive grounded answers in the same language.
- **Streaming Responses**: Real-time token streaming via xAI Grok API (with toggleable fallback).
- **Prompt-Injection Defense**: Retrieved PDF excerpts are isolated in `<context>` tags and treated as untrusted reference data.
- **Credential Safety**: `XAI_API_KEY` is loaded from `.env`, redacted from logs, and never exposed in the Streamlit UI.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["Uploaded PDFs"] --> B["PDF Validator & PyPDFLoader"]
    B --> C["RecursiveCharacterTextSplitter (Chunking + Metadata)"]
    C --> D["Hugging Face Embeddings (all-MiniLM-L6-v2)"]
    D --> E["Persistent FAISS Vector Store + Manifest"]

    Q["User Question (English / Hindi)"] --> H["Query Contextualizer (Chat History)"]
    H --> R{"Hybrid Retriever"}
    E --> R
    R -->|Dense| F["FAISS Similarity Search"]
    R -->|Lexical| M["BM25Okapi Search"]
    F --> X["RRF Fusion + Optional Cross-Encoder Reranker"]
    M --> X
    X --> P["Grounded Prompt Template + Context"]
    P --> G["xAI Grok API (https://api.x.ai/v1)"]
    G --> O["Streaming Answer + PDF Page Citations"]
```

---

## 🛠️ Technology Stack

| Component | Technology |
| :--- | :--- |
| **Frontend** | Streamlit |
| **RAG Framework** | LangChain (`langchain`, `langchain-community`, `langchain-openai`, `langchain-huggingface`, `langchain-text-splitters`) |
| **LLM** | xAI Grok API (`https://api.x.ai/v1`) via `ChatOpenAI` |
| **Embeddings** | Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Database** | FAISS (`faiss-cpu`) |
| **Hybrid Search** | `rank-bm25` + FAISS |
| **Reranker (Optional)** | `sentence-transformers` CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| **PDF Loader** | `pypdf` (`PyPDFLoader`) |
| **Configuration** | `python-dotenv` |
| **Testing** | `pytest` |

---

## 📁 Project Folder Structure

```text
.
├── app.py                      # Streamlit frontend application
├── requirements.txt            # Compatible Python dependencies
├── .env                        # Local secrets (ignored by git)
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules
├── README.md                   # Project documentation
│
├── config/
│   ├── __init__.py
│   └── settings.py             # Environment & application settings
│
├── backend/
│   ├── __init__.py
│   ├── pdf_loader.py           # PDF validation, saving & PyPDFLoader extraction
│   ├── text_splitter.py        # RecursiveCharacterTextSplitter chunking
│   ├── embeddings.py           # Cached Hugging Face embeddings loader
│   ├── vector_store.py         # Persistent FAISS index & SHA-256 manifest
│   ├── retriever.py            # FAISS, Hybrid (FAISS + BM25) & Cross-Encoder reranker
│   ├── llm.py                  # xAI Grok ChatOpenAI integration & error mapping
│   ├── prompt_templates.py     # Grounded bilingual & anti-injection prompts
│   └── rag_chain.py            # End-to-end RAGPipeline (sync + streaming)
│
├── utils/
│   ├── __init__.py
│   ├── helpers.py              # Hashing, file validation, language detection
│   └── logger.py               # Structured logger with API key redaction
│
├── data/
│   └── uploads/                # Saved uploaded PDFs
│
├── vectorstore/                # Persisted FAISS index & manifest.json
│
└── tests/
    ├── __init__.py
    ├── conftest.py             # Fixtures, test PDF builder, deterministic embeddings
    ├── test_pdf_loader.py      # PDF upload, validation, splitting & error tests
    ├── test_retriever.py       # Persistence, duplicate detection, hybrid & filter tests
    └── test_rag_pipeline.py    # Bilingual QA, follow-ups, citations & Grok error tests
```

---

## 🚀 Installation & Setup

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Grok API Key (`.env`)

1. Sign in to the xAI Console (`https://console.x.ai/`) and create an API key.
2. Copy `.env.example` to `.env` (if `.env` does not already exist) and add your key:

```env
XAI_API_KEY=your_actual_xai_api_key
XAI_MODEL=grok-4.7
XAI_BASE_URL=https://api.x.ai/v1
XAI_TEMPERATURE=0.2
```

#### Environment Variables Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `XAI_API_KEY` | *(required)* | Your xAI Grok API key (never committed to git) |
| `XAI_MODEL` | `grok-4.7` | Supported Grok model ID (e.g., `grok-4.7`, `grok-4.20-reasoning`, `grok-4.20-non-reasoning`, `grok-4.6`) |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | OpenAI-compatible xAI API base URL |
| `XAI_TEMPERATURE` | `0.2` | Generation temperature (`0.0` – `2.0`) |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Optional cross-encoder reranker model |
| `CHUNK_SIZE` | `1000` | Default character chunk size |
| `CHUNK_OVERLAP` | `200` | Default character overlap between chunks |
| `TOP_K` | `4` | Default number of chunks retrieved |
| `MAX_UPLOAD_SIZE_MB` | `50` | Maximum allowed file size per PDF |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## ▶️ Running the Chatbot

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser:
1. Upload one or more PDF files in the left sidebar.
2. Click **🚀 Process Documents** to extract text, chunk, embed, and save to FAISS.
3. Ask questions in **English** or **Hindi (हिंदी)** in the chat box.
4. Expand **📚 Source Citations** below any response to view PDF filenames, page numbers, similarity scores, and matching snippets.

---

## 🧪 Running Tests

Run the full automated test suite with `pytest`:

```bash
pytest -v
```

The test suite verifies:
- Single & multi-PDF upload, validation, and chunking
- Empty, corrupted, wrong-type, and scanned image-only PDF handling
- SHA-256 duplicate PDF detection
- Local FAISS persistence & document removal
- Hybrid retrieval (FAISS + BM25) & metadata filtering
- English and Hindi QA, follow-up contextualization, streaming, and citations
- Missing API key and Grok API error handling (`401`, `429`, `404`, connection timeout)

---

## 🔧 Troubleshooting

- **`XAI_API_KEY is not configured`**: Ensure `.env` exists in the project root with a valid `XAI_API_KEY=...` and click **Reload .env** in the sidebar (or restart Streamlit).
- **`Authentication failed with the Grok API (401)`**: Verify your key in `https://console.x.ai/` has not expired or been revoked.
- **`The Grok model ... is unavailable or unsupported`**: Select `grok-4.7` in the sidebar or click **Fetch Models** in the sidebar to list models active for your account. Check `https://docs.x.ai/docs/models` for current model IDs.
- **`No extractable text was found ... scanned image-only PDF`**: `PyPDFLoader` reads embedded text layers. Run OCR (e.g., Adobe Acrobat or `ocrmypdf`) on scanned PDFs before uploading.
- **Embedding model mismatch error**: If you change `EMBEDDING_MODEL` in `.env` after indexing PDFs, click **Clear All Documents** in the sidebar (or delete files inside `vectorstore/` except `.gitkeep`) and re-index your PDFs.
- **First-run embedding download**: `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) downloads automatically from Hugging Face on first use and is cached locally afterwards.

