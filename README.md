# Multimodal RAG AI Bot

A production-ready Retrieval-Augmented Generation chatbot that supports **documents, images, audio, and video**. Upload any file and chat with its content using Azure OpenAI.

![Architecture](https://img.shields.io/badge/Architecture-RAG-blue) ![Backend](https://img.shields.io/badge/Backend-FastAPI-green) ![Frontend](https://img.shields.io/badge/Frontend-Next.js-black) ![Vector DB](https://img.shields.io/badge/VectorDB-Pinecone-purple)

---

## Architecture

```
User → Next.js UI → FastAPI Backend
                        ├── Ingestion Pipeline
                        │   ├── Extract (PDF/DOCX/TXT/CSV/PPTX/Image/Audio/Video)
                        │   ├── Semantic Chunking (NLTK sentence boundaries)
                        │   ├── Embed (Azure OpenAI Embeddings)
                        │   └── Store (Pinecone Vector DB)
                        │
                        └── RAG Query Pipeline
                            ├── Embed Query → Pinecone Similarity Search
                            ├── Build Prompt (System + Context + History)
                            ├── Stream Response (Azure OpenAI Chat)
                            └── Return Citations
```

### Supported File Types

| Type | Formats | Processing |
|------|---------|-----------|
| Documents | PDF, DOCX, TXT, CSV, PPTX | Text extraction, table parsing |
| Images | PNG, JPG, JPEG | OCR (Tesseract) |
| Audio | MP3, WAV | Speech-to-text (Azure Whisper) |
| Video | MP4 | Audio transcription + keyframe OCR |

---

## Prerequisites

- **Python 3.10+**
- **Node.js 18+**
- **Azure OpenAI** resource with:
  - Embedding model deployment (e.g., `text-embedding-ada-002`)
  - Chat model deployment (e.g., `gpt-4o`)
- **Pinecone** account with API key
- **FFmpeg** (for audio/video processing) — [Download](https://ffmpeg.org/download.html)
- **Tesseract OCR** (for image text extraction) — [Download](https://github.com/tesseract-ocr/tesseract)

---

## Setup

### 1. Clone & Configure

```bash
cd RAG_Ai_chatbot

# Configure environment variables
cp backend/.env.example backend/.env
# Edit backend/.env with your actual credentials
```

### 2. Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (runs automatically on first use)
python -c "import nltk; nltk.download('punkt_tab')"

# Start the server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start the dev server
npm run dev
```

The app will be available at **http://localhost:3000**.

---

## Environment Variables

Edit `backend/.env`:

```env
# Azure OpenAI - Embeddings
AZURE_OPENAI_EMBEDDING_API_KEY=your-embedding-key
AZURE_OPENAI_EMBEDDING_ENDPOINT=https://your-embedding-resource.cognitiveservices.azure.com/
AZURE_OPENAI_EMBEDDING_API_VERSION=2023-05-15
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-ada-002
EMBEDDING_DIMENSION=1536

# Azure OpenAI - Chat
AZURE_OPENAI_CHAT_API_KEY=your-chat-key
AZURE_OPENAI_CHAT_ENDPOINT=https://your-chat-resource.cognitiveservices.azure.com/
AZURE_OPENAI_CHAT_API_VERSION=2024-02-15-preview
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o

# Pinecone
PINECONE_API_KEY=your-pinecone-key
PINECONE_INDEX_NAME=rag-multimodal
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# RAG Settings
TOP_K=5
SCORE_THRESHOLD=0.7
CHUNK_SIZE=512
CHUNK_OVERLAP=50
```

---

## Azure OpenAI Setup

1. Go to [Azure Portal](https://portal.azure.com) → Create an **Azure OpenAI** resource
2. Navigate to **Azure AI Foundry** → **Deployments**
3. Deploy two models:
   - **Embedding**: `text-embedding-ada-002` (or `text-embedding-3-small`)
   - **Chat**: `gpt-4o` (or `gpt-4-turbo`)
4. Copy the **API keys** and **endpoint** from the resource's Keys & Endpoint page
5. Note the **deployment names** you chose

---

## Pinecone Setup

1. Sign up at [Pinecone.io](https://www.pinecone.io/)
2. Create a project and get your **API key**
3. The app auto-creates the index on first startup
4. Default config: `cosine` similarity, dimension `1536`

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/upload/` | Upload files for indexing |
| `GET` | `/api/upload/status/{task_id}` | Check indexing status |
| `POST` | `/api/chat` | Chat with uploaded content (supports streaming) |
| `POST` | `/api/chat/clear` | Clear conversation history |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/stats` | Pinecone index statistics |

---

## Sample Test Queries

After uploading files, try these queries:

1. **Factual retrieval**: *"What are the key findings mentioned in the document?"*
2. **Summarization**: *"Summarize the main points from the uploaded PDF."*
3. **Specific lookup**: *"What does page 3 say about the project timeline?"*
4. **Cross-file**: *"Compare the data in the CSV with what the report says."*
5. **Image content**: *"What text is visible in the uploaded image?"*
6. **Audio content**: *"What was discussed in the audio recording?"*
7. **Hallucination test**: *"What is the capital of France?"* → Should respond with "Not found in uploaded data"
8. **Follow-up**: Ask a question, then ask *"Can you elaborate on that?"*

---

## Project Structure

```
RAG_Ai_chatbot/
├── backend/
│   ├── main.py                      # FastAPI entry point
│   ├── config.py                    # Environment configuration
│   ├── requirements.txt
│   ├── .env.example
│   ├── ingestion/
│   │   ├── router.py                # Upload endpoints
│   │   ├── pipeline.py              # Ingestion orchestrator
│   │   ├── extractors.py            # Multi-format extractors
│   │   └── chunker.py               # Semantic chunking
│   ├── embeddings/
│   │   └── azure_embeddings.py      # Azure embedding client
│   ├── vector_store/
│   │   └── pinecone_store.py        # Pinecone wrapper
│   ├── retriever/
│   │   └── semantic_retriever.py    # Similarity search
│   ├── rag_chain/
│   │   └── chain.py                 # RAG + streaming + memory
│   ├── prompts/
│   │   └── system_prompt.py         # Anti-hallucination prompt
│   └── utils/
│       └── helpers.py               # Utilities
└── frontend/
    ├── src/
    │   ├── app/
    │   │   ├── layout.tsx           # Root layout
    │   │   ├── page.tsx             # Main page
    │   │   └── globals.css          # Design system
    │   └── components/
    │       ├── ChatInterface.tsx     # Chat UI + SSE consumer
    │       ├── MessageBubble.tsx     # Message with citations
    │       └── FileUpload.tsx        # Drag & drop upload
    └── package.json
```

---

## Key Design Decisions

- **Semantic chunking** over fixed-size: Uses NLTK sentence boundaries for better embedding quality
- **Separate API keys**: Embedding and chat models can use different Azure resources
- **Background indexing**: File processing doesn't block the upload response
- **In-memory conversation store**: Simple and fast; swap for Redis in production
- **Score threshold filtering**: Only returns chunks above 0.7 similarity to reduce noise
- **System prompt engineering**: Prevents hallucination, enforces citations, handles missing context

---

## License

MIT
