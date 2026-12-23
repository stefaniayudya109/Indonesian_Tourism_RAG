"""
FastAPI Server utama untuk Indonesian Tourism RAG Chatbot.
"""
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import BASE_DIR, FAISS_INDEX_PATH, TOP_K
from backend.llm import LLMGenerator
from backend.retriever import FAISSRetriever
from backend.scraper import OUTPUT_TXT_FILE

retriever = FAISSRetriever()
llm_generator: Optional[LLMGenerator] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_generator
    print("Initializing FastAPI server...")

    if not FAISS_INDEX_PATH.exists() or not OUTPUT_TXT_FILE.exists():
        print("Index FAISS atau file .txt belum ada! Menjalankan ingest pipeline...")
        from backend.ingest import ingest
        ingest()

    retriever.load()

    try:
        llm_generator = LLMGenerator()
        print("LLM Generator (Groq) initialized.")
    except Exception as e:
        print(f"Warning LLM Generator: {e}")
        print("Sistem akan berjalan dalam mode fallback (retrieval-only) jika GROQ_API_KEY belum diset.")

    yield
    print("Shutting down FastAPI server...")


app = FastAPI(
    title="Indonesian Tourism RAG Chatbot",
    description="API Chatbot Q&A & Summarization Wisata Indonesia berbasis RAG (Sentence-Transformers + FAISS + Groq LLM)",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    top_k: int = TOP_K
    mode: Literal["auto", "qa", "summarize"] = "auto"


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    query: str
    mode: str


def detect_mode(message: str, requested_mode: str) -> Literal["qa", "summarize"]:
    if requested_mode in ("qa", "summarize"):
        return requested_mode
    lowered = message.lower()
    if any(k in lowered for k in ["ringkas", "rangkum", "summarize", "summary", "poin-poin", "tl;dr"]):
        return "summarize"
    return "qa"


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")

    try:
        active_mode = detect_mode(request.message, request.mode)

        # 1. Retrieve chunks dari FAISS
        results = retriever.retrieve(request.message, top_k=request.top_k)

        # Format sources + identitas chunk
        sources = [
            {
                "doc_id": doc.get("doc_id"),
                "chunk_id": doc.get("chunk_id"),
                "destination": doc.get("destination") or f"Doc #{doc.get('doc_id', '?')}",
                "province": doc.get("province", "Indonesia"),
                "type": doc.get("type", "Chunk Teks Wisata"),
                "best_time": doc.get("best_time", "Sesuai Artikel"),
                "ticket_range": doc.get("ticket_range", "Sesuai Artikel"),
                "popularity": doc.get("popularity", "-"),
                "score": round(float(doc.get("score", 0.0)), 4),
                "snippet": (doc.get("description") or doc.get("text", ""))[:180] + "...",
            }
            for doc in results
        ]

        # 2. Generate (QA / Summarize) + Fallback aman
        if llm_generator is not None:
            context = retriever.build_context(results)
            answer = llm_generator.generate(request.message, context, mode=active_mode)

            if not answer or answer.startswith("Terjadi kesalahan saat menghubungi LLM:"):
                answer = llm_generator.generate_fallback(request.message, results, mode=active_mode)
                response_mode = f"{active_mode}_fallback"
            else:
                response_mode = f"rag_groq_{active_mode}"
        else:
            answer = FAISSRetriever_fallback(request.message, results, mode=active_mode)
            response_mode = f"retrieval_only_fallback_{active_mode}"

        return ChatResponse(
            answer=answer,
            sources=sources,
            query=request.message,
            mode=response_mode,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


def FAISSRetriever_fallback(
    query: str,
    results: list[dict],
    mode: Literal["qa", "summarize"] = "qa",
) -> str:
    if not results:
        return "Maaf, tidak ada informasi yang ditemukan."
    if llm_generator is not None:
        return llm_generator.generate_fallback(query, results, mode=mode)

    header = (
        f"Ringkasan ekstraktif (fallback) untuk: '{query}'\n\n"
        if mode == "summarize"
        else f"Berikut informasi artikel yang relevan untuk query: '{query}':\n\n"
    )
    lines = [header]
    for i, doc in enumerate(results, 1):
        label = doc.get("destination") or f"Doc #{doc.get('doc_id', '?')} | Chunk #{doc.get('chunk_id', '?')}"
        lines.append(f"{i}. **{label}** ({doc.get('province', 'Indonesia')}) — {doc.get('text', '')}\n")
    return "\n".join(lines)


# Serve Frontend static files
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(str(frontend_dir / "index.html"))