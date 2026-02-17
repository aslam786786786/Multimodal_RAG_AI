# 📚 RAG AI Chatbot — Full Project Documentation

A complete guide explaining **every file**, **every package**, **every .env variable**, and the overall **architecture** of the Multimodal RAG AI Chatbot.

---

## 🏗️ Architecture Overview

```
User types a question
        │
        ▼
┌──────────────────┐
│   Frontend       │  (Next.js — React UI)
│   localhost:3000  │
└──────┬───────────┘
       │ HTTP POST /api/chat
       ▼
┌──────────────────┐
│   Backend        │  (FastAPI — Python)
│   localhost:8000  │
└──────┬───────────┘
       │
       ▼
┌──────────────────────────────────┐
│   Intent Classifier              │
│   (Detects what kind of query)   │
└──────┬───────────┬──────────┬───┘
       │           │          │
  general_chat  web_search  rag_query
       │           │          │
       ▼           ▼          ▼
  Direct LLM    DuckDuckGo  Pinecone DB
  Response      Search +    (Vector Search) +
               LLM Answer   LLM Answer
```

### How It Works (Step by Step)

1. **User sends a message** from the frontend (React/Next.js)
2. **Backend receives it** at `/api/chat` endpoint (FastAPI)
3. **Intent Classifier** analyzes the message and decides:
   - `"general_chat"` → greetings, jokes, casual talk → **LLM answers directly**
   - `"web_search"` → news, weather, facts → **searches the web, then LLM answers**
   - `"rag_query"` → questions about uploaded files → **searches Pinecone DB, then LLM answers**
4. **Response streams back** to the frontend token-by-token (SSE)

---

## 📁 Project File Structure

```
RAG_Ai_chatbot/
├── backend/                    ← Python FastAPI server
│   ├── main.py                 ← App entry point, all API routes
│   ├── config.py               ← Loads all settings from .env
│   ├── intent_classifier.py    ← NEW: Detects query type (chat/search/RAG)
│   ├── web_search.py           ← NEW: DuckDuckGo web search
│   ├── requirements.txt        ← All Python packages
│   ├── .env                    ← Secret keys & settings
│   ├── .env.example            ← Template for .env (no secrets)
│   │
│   ├── embeddings/
│   │   └── azure_embeddings.py ← Converts text → number vectors
│   │
│   ├── vector_store/
│   │   └── pinecone_store.py   ← Stores/searches vectors in Pinecone DB
│   │
│   ├── retriever/
│   │   └── semantic_retriever.py ← Finds relevant document chunks
│   │
│   ├── rag_chain/
│   │   └── chain.py            ← MODIFIED: Core logic (now with 3 modes)
│   │
│   ├── prompts/
│   │   └── system_prompt.py    ← MODIFIED: LLM personality/rules (3 prompts)
│   │
│   ├── ingestion/
│   │   ├── router.py           ← Upload API endpoint
│   │   ├── pipeline.py         ← File processing pipeline
│   │   ├── extractors.py       ← Extract text from PDF, DOCX, images, etc.
│   │   └── chunker.py          ← Split text into small chunks
│   │
│   └── uploads/                ← Where uploaded files are saved
│
├── frontend/                   ← Next.js React app
│   └── src/
│       ├── app/
│       │   ├── page.tsx        ← Main page layout (sidebar + chat area)
│       │   ├── layout.tsx      ← HTML layout wrapper
│       │   └── globals.css     ← All CSS styles
│       └── components/
│           ├── ChatInterface.tsx  ← MODIFIED: Chat input & message stream
│           ├── MessageBubble.tsx  ← Single message display (with markdown)
│           └── FileUpload.tsx     ← File upload drag-and-drop component
│
└── README.md                   ← Project overview
```

---

## 📄 Backend Files — What Each Does & Why

### `main.py` — The App Entry Point

**Why**: Every FastAPI app needs a main file that defines the API routes and starts the server.

**What it does**:
- Creates the FastAPI app
- Sets up CORS (so frontend can talk to backend)
- Defines all API endpoints:
  - `GET /api/health` — check if server is running
  - `GET /api/stats` — get Pinecone vector count
  - `POST /api/chat` — send a message, get a response
  - `POST /api/chat/clear` — clear conversation history
  - `DELETE /api/index/purge` — delete all vectors

**Example**: When you type "Hi" in the chat, the frontend sends:
```json
POST /api/chat
{
  "query": "Hi",
  "session_id": "abc-123",
  "stream": true
}
```

---

### `config.py` — Settings Manager

**Why**: Instead of writing API keys directly in code (unsafe!), we load them from a `.env` file.

**What it does**:
- Uses `pydantic-settings` to read the `.env` file
- Creates a `settings` object that other files import
- Provides default values for optional settings

**Example**:
```python
from config import settings

print(settings.azure_openai_chat_deployment)  # "gpt-5.2-chat"
print(settings.top_k)                         # 5
```

---

### `intent_classifier.py` — Query Type Detector ⭐ NEW

**Why**: Before this, *every* question went to RAG (document search). So "Hi" got "Not found in uploaded data." Now we first detect what *kind* of question it is.

**What it does**:
1. **Fast heuristic check** — if the query matches common greetings (hi, hello, how are you), it instantly returns `"general_chat"` without calling the LLM
2. **LLM classification** — for other queries, sends them to the LLM with a classification prompt

**Three categories**:
| Intent | When | Example |
|---|---|---|
| `general_chat` | Greetings, casual talk | "Hi", "How are you?", "Tell me a joke" |
| `web_search` | Real-time / world info | "Latest AI news", "Weather in Tokyo" |
| `rag_query` | About uploaded documents | "What does my PDF say about X?" |

**Example flow**:
```
User: "Hello!"
→ Heuristic match: "hello" is in greeting list
→ Returns: "general_chat"
→ No LLM call needed (fast!)

User: "What is the capital of France?"
→ No heuristic match
→ LLM classifies: {"intent": "web_search"}
→ Returns: "web_search"
```

---

### `web_search.py` — Web Search Engine ⭐ NEW

**Why**: For questions about current events or general knowledge, we need real-time data from the internet.

**What it does**:
- Uses the `duckduckgo-search` library (free, no API key needed)
- Searches the web for the query
- Returns top 5 results with title, URL, and snippet
- Formats results into a context block for the LLM

**Example**:
```python
from web_search import search_web, format_search_results

results = search_web("latest AI news", max_results=3)
# Returns:
# [
#   {"title": "AI breakthrough...", "url": "https://...", "snippet": "..."},
#   {"title": "OpenAI launches...", "url": "https://...", "snippet": "..."},
# ]

context = format_search_results(results)
# Returns formatted text the LLM can read
```

---

### `prompts/system_prompt.py` — LLM Personality & Rules

**Why**: The system prompt tells the LLM *how* to behave. Different modes need different rules.

**What it has (3 prompts)**:

| Prompt | Used For | Key Rule |
|---|---|---|
| `SYSTEM_PROMPT` (RAG) | Document questions | "Answer ONLY from uploaded documents" |
| `CHAT_SYSTEM_PROMPT` | General chat | "Be friendly, conversational, no citations needed" |
| `WEB_SEARCH_SYSTEM_PROMPT` | Web search answers | "Answer from search results, include URLs" |

---

### `rag_chain/chain.py` — The Brain 🧠

**Why**: This is the core orchestration file. It decides *what* to do with each query and generates the response.

**What it does**:
1. **Classifies intent** using `intent_classifier.py`
2. **Routes to the right handler**:
   - `general_chat` → builds chat messages → calls LLM directly
   - `web_search` → searches web → builds context → calls LLM
   - `rag_query` → searches Pinecone → builds context → calls LLM
3. **Manages conversation history** per session (remembers past messages)
4. **Supports both streaming and non-streaming** responses

**Key functions**:
```
query_rag()          → Non-streaming (returns full answer at once)
stream_rag()         → Streaming (sends tokens one-by-one via SSE)
  ├── _stream_general_chat()     → For greetings/chat
  ├── _stream_web_search()       → For web queries
  └── _stream_rag_documents()    → For document queries
```

---

### `embeddings/azure_embeddings.py` — Text → Numbers

**Why**: To search for similar content, we need to convert text into numerical vectors (embeddings). Pinecone stores and searches these vectors.

**What it does**:
- Connects to Azure OpenAI's embedding API
- Converts text → 1536-dimensional vector (list of numbers)
- Processes in batches of 16 (Azure limit)

**Example**:
```python
from embeddings.azure_embeddings import embed_query

vector = embed_query("What is machine learning?")
# Returns: [0.0123, -0.0456, 0.0789, ... ] (1536 numbers)
```

---

### `vector_store/pinecone_store.py` — Vector Database

**Why**: We need a database that can find "similar" text fast. Pinecone is a vector database that does cosine similarity search.

**What it does**:
- Creates/connects to a Pinecone index
- Upserts (stores) vectors with metadata
- Queries for similar vectors
- Deletes vectors by file name
- Gets index statistics

---

### `retriever/semantic_retriever.py` — Document Finder

**Why**: Bridges the gap between the user's question and the Pinecone database.

**What it does**:
1. Takes the user's question
2. Converts it to an embedding
3. Searches Pinecone for similar chunks
4. Filters by score threshold (default: 0.7)
5. Deduplicates results
6. Returns `RetrievalResult` objects with text, score, and metadata

---

### `ingestion/` — File Processing Pipeline

| File | What It Does |
|---|---|
| `router.py` | FastAPI endpoint for file uploads (`POST /api/upload`) |
| `pipeline.py` | Orchestrates: extract → chunk → embed → store |
| `extractors.py` | Extracts text from PDFs, DOCX, PPTX, images (OCR), audio, video |
| `chunker.py` | Splits long text into small overlapping chunks (512 chars default) |

**Flow**:
```
User uploads PDF → router.py → pipeline.py
  → extractors.py (extract text from PDF)
  → chunker.py (split into chunks)
  → azure_embeddings.py (convert to vectors)
  → pinecone_store.py (store in database)
```

---

## 🎨 Frontend Files

### `app/page.tsx` — Main Page

The root page. Contains:
- **Sidebar**: file upload area, uploaded files list, vector count, clear history button
- **Chat area**: renders `ChatInterface` component

### `components/ChatInterface.tsx` — Chat Logic

Handles:
- User input (textarea)
- Sending messages to the backend (`POST /api/chat`)
- Parsing SSE (Server-Sent Events) stream
- Displaying streaming tokens in real-time
- Collecting citations after stream ends

### `components/MessageBubble.tsx` — Message Display

Renders a single message with:
- User (👤) or Assistant (🤖) avatar
- Markdown rendering (for assistant messages)
- Expandable source citations
- Streaming typing indicator

### `components/FileUpload.tsx` — File Upload

Drag-and-drop file upload component that:
- Accepts PDFs, DOCX, images, audio, video
- Sends files to `POST /api/upload`
- Tracks upload progress

---

## 📦 Packages & Libraries

### Backend (`requirements.txt`)

| Package | Version | Why It's Needed |
|---|---|---|
| `fastapi` | 0.115.6 | Web framework — handles all API routes |
| `uvicorn` | 0.34.0 | ASGI server — runs the FastAPI app |
| `python-multipart` | 0.0.20 | Handles file upload form data |
| `sse-starlette` | 2.2.1 | Server-Sent Events for streaming |
| `openai` | 1.59.5 | Azure OpenAI SDK — embeddings + chat |
| `pinecone-client` | 5.0.1 | Pinecone vector database SDK |
| `PyMuPDF` | 1.25.1 | Extract text from PDF files |
| `python-docx` | 1.1.2 | Extract text from .docx files |
| `python-pptx` | 1.0.2 | Extract text from .pptx files |
| `pandas` | 2.2.3 | Read Excel/CSV data |
| `openpyxl` | 3.1.5 | Excel file support for pandas |
| `Pillow` | 11.1.0 | Image processing |
| `pytesseract` | 0.3.13 | OCR — extract text from images |
| `pydub` | 0.25.1 | Audio file processing |
| `nltk` | 3.9.1 | Natural language processing (sentence splitting) |
| `numpy` | 2.2.1 | Numerical operations for embeddings |
| `pydantic-settings` | 2.7.1 | Load .env into typed Python settings |
| `python-dotenv` | 1.0.1 | Read .env files |
| `aiofiles` | 24.1.0 | Async file operations |
| `uuid6` | 2024.7.10 | Generate unique IDs for chunks |
| `duckduckgo-search` | ≥7.0.0 | ⭐ NEW — Free web search (no API key!) |

### Frontend (`package.json`)

| Package | Why It's Needed |
|---|---|
| `next` | React framework with routing & SSR |
| `react` / `react-dom` | UI library |
| `react-markdown` | Renders markdown in chat messages |
| `typescript` | Type safety |

---

## 🔐 `.env` File — Every Variable Explained

```bash
# ============================================
# Azure OpenAI - Embeddings
# ============================================
AZURE_OPENAI_EMBEDDING_API_KEY=xxxxx
# ↑ API key for the embedding model (converts text → vectors)

AZURE_OPENAI_EMBEDDING_ENDPOINT=https://your-resource.cognitiveservices.azure.com/
# ↑ URL of your Azure OpenAI embedding resource

AZURE_OPENAI_EMBEDDING_API_VERSION=2023-05-15
# ↑ API version to use (keep as-is unless Azure docs say otherwise)

AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-ada-002
# ↑ Name of your deployed embedding model in Azure

EMBEDDING_DIMENSION=1536
# ↑ Size of embedding vectors (1536 for ada-002)

# ============================================
# Azure OpenAI - Chat
# ============================================
AZURE_OPENAI_CHAT_API_KEY=xxxxx
# ↑ API key for the chat model (generates responses)

AZURE_OPENAI_CHAT_ENDPOINT=https://your-resource.cognitiveservices.azure.com/
# ↑ URL of your Azure OpenAI chat resource

AZURE_OPENAI_CHAT_API_VERSION=2024-02-15-preview
# ↑ API version for chat completions

AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-5.2-chat
# ↑ Name of your deployed chat model (e.g., gpt-4o, gpt-5.2-chat)

# ============================================
# Pinecone Configuration
# ============================================
PINECONE_API_KEY=pcsk_xxxxx
# ↑ Your Pinecone API key (from pinecone.io dashboard)

PINECONE_INDEX_NAME=rag-multimodal
# ↑ Name of your Pinecone index (created automatically if missing)

PINECONE_CLOUD=aws
# ↑ Cloud provider for Pinecone (aws, gcp, or azure)

PINECONE_REGION=us-east-1
# ↑ Region for the Pinecone index

# ============================================
# RAG Configuration
# ============================================
TOP_K=5
# ↑ How many document chunks to retrieve per query

SCORE_THRESHOLD=0.7
# ↑ Minimum similarity score (0-1). Chunks below this are ignored.
#   Lower = more results but less relevant
#   Higher = fewer results but more accurate

CHUNK_SIZE=512
# ↑ Max characters per text chunk when splitting documents

CHUNK_OVERLAP=50
# ↑ Characters of overlap between chunks (to avoid cutting sentences)

# ============================================
# App Configuration
# ============================================
UPLOAD_DIR=./uploads
# ↑ Directory where uploaded files are temporarily stored

MAX_FILE_SIZE_MB=50
# ↑ Maximum allowed file size for uploads

ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
# ↑ CORS — which frontend URLs are allowed to access the API
```

---

## 🔄 What Changed (New Feature: General Chat & Web Search)

### New Files Created

| File | Purpose |
|---|---|
| `intent_classifier.py` | Detects if a query is a greeting, web search, or document question |
| `web_search.py` | Searches the web using DuckDuckGo (free, no API key) |

### Existing Files Modified

| File | What Changed |
|---|---|
| `prompts/system_prompt.py` | Added 2 new prompts (chat + web search) |
| `rag_chain/chain.py` | Added intent routing + chat/web handlers |
| `requirements.txt` | Added `duckduckgo-search` package |
| `ChatInterface.tsx` | Updated placeholder text |

### Before vs After

**Before**: Every query → Embed → Search Pinecone → LLM answers from documents only
```
"Hi" → Pinecone search → No results → "❌ Not found in uploaded data"
```

**After**: Every query → Classify intent → Route to correct handler
```
"Hi"                    → general_chat  → "Hello! How can I help you? 😊"
"Latest AI news"        → web_search    → Searches web → "Here are the latest..."
"What does my PDF say?" → rag_query     → Searches Pinecone → "According to your document..."
```

---

## 🚀 How To Run

### Backend
```bash
cd backend
pip install -r requirements.txt   # Install packages
uvicorn main:app --reload         # Start on :8000
```

### Frontend
```bash
cd frontend
npm install          # Install packages
npm run dev          # Start on :3000
```

### Open in Browser
```
http://localhost:3000
```
