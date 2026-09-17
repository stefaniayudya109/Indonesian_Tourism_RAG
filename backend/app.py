"""
FastAPI Server utama untuk Indonesian Tourism RAG Chatbot.
"""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.config import FAISS_INDEX_PATH, BASE_DIR, TOP_K
from backend.scraper import OUTPUT_TXT_FILE
from backend.retriever import FAISSRetriever
from backend.llm import LLMGenerator

retriever = FAISSRetriever()
llm_generator = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_generator
    print("Initializing FastAPI server...")
    
    # Check if index and raw text file exist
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
    description="API Chatbot Q&A Wisata Indonesia berbasis RAG (Sentence-Transformers + FAISS + Groq LLM)",
    version="1.0.0",
    lifespan=lifespan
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

class ChatResponse(BaseModel):
    answer: str
    sources: list[dict]
    query: str
    mode: str

@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Pesan tidak boleh kosong.")
    
    try:
        # 1. Retrieve
        results = retriever.retrieve(request.message, top_k=request.top_k)
        
        # Format sources safely using doc.get()
        sources = [
            {
                "destination": doc.get("destination", "Destinasi Wisata"),
                "province": doc.get("province", "Indonesia"),
                "type": doc.get("type", "Informasi Wisata"),
                "best_time": doc.get("best_time", "Sesuai Artikel"),
                "ticket_range": doc.get("ticket_range", "Sesuai Artikel"),
                "popularity": doc.get("popularity", "-"),
                "score": round(doc.get("score", 0.0), 4),
                "snippet": doc.get("description", doc.get("text", ""))[:180] + "..."
            }
            for doc in results
        ]
        
        # 2. LLM Generate
        mode = "rag_groq"
        if llm_generator is not None:
            context = retriever.build_context(results)
            answer = llm_generator.generate(request.message, context)
        else:
            mode = "retrieval_only_fallback"
            answer = FAISSRetriever_fallback(request.message, results)
            
        return ChatResponse(
            answer=answer,
            sources=sources,
            query=request.message,
            mode=mode
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

def FAISSRetriever_fallback(query: str, results: list[dict]) -> str:
    if not results:
        return "Maaf, tidak ada informasi yang ditemukan."
    res = f"Berikut informasi artikel yang relevan untuk query: '{query}':\n\n"
    for i, doc in enumerate(results, 1):
        res += f"{i}. **{doc.get('destination', 'Wisata')}** ({doc.get('province', 'Indonesia')})\n"
        res += f"   - {doc.get('text', '')}\n\n"
    return res

# Serve Frontend static files
frontend_dir = BASE_DIR / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

    @app.get("/")
    async def serve_index():
        return FileResponse(str(frontend_dir / "index.html"))
