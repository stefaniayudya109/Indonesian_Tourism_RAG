"""
LLM Integration: Generate jawaban & ringkasan menggunakan Gemini API (default)
atau Groq API, dengan fallback ekstraktif bila API tidak tersedia.
"""
import os
import re
from typing import Literal, Optional

from backend.config import (
    GROQ_API_KEY,
    GROQ_MAX_TOKENS,
    GROQ_MODEL,
    GROQ_TEMPERATURE,
    SYSTEM_PROMPT,
)

ModeType = Literal["qa", "summarize"]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()


class LLMGenerator:
    """Generator jawaban dan ringkasan multi-provider (Gemini / Groq)."""

    def __init__(self):
        self._provider: Optional[str] = None
        self._gemini_client = None
        self._groq_client = None

        use_gemini = LLM_PROVIDER == "gemini" or (LLM_PROVIDER == "auto" and bool(GEMINI_API_KEY))
        use_groq = LLM_PROVIDER == "groq" or (LLM_PROVIDER == "auto" and bool(GROQ_API_KEY))

        if use_gemini:
            if not GEMINI_API_KEY:
                raise ValueError("GEMINI_API_KEY tidak ditemukan di .env.")
            from google import genai
            self._gemini_client = genai.Client(api_key=GEMINI_API_KEY)
            self._provider = "gemini"
        elif use_groq:
            if not GROQ_API_KEY:
                raise ValueError("GROQ_API_KEY tidak ditemukan di .env.")
            from groq import Groq
            self._groq_client = Groq(api_key=GROQ_API_KEY)
            self._provider = "groq"
        else:
            raise ValueError(
                "Tidak ada API key LLM (GEMINI_API_KEY atau GROQ_API_KEY). "
                "Sistem akan memakai mode fallback retrieval-only."
            )

    def _build_prompt(self, query: str, context: str, mode: ModeType) -> tuple[str, float]:
        if mode == "summarize":
            user_prompt = (
                "Tugasmu adalah MERANGKUM informasi dari konteks RAG berikut "
                "untuk memenuhi permintaan user.\n\n"
                f"--- KONTEKS ---\n{context}\n--- AKHIR KONTEKS ---\n\n"
                f"Permintaan ringkasan: {query}\n\n"
                "Aturan:\n"
                "1. Gunakan HANYA fakta yang ada di konteks (jangan mengarang).\n"
                "2. Sajikan dalam 3-5 poin ringkas dan jelas (plus 1 kalimat kesimpulan).\n"
                "3. Cantumkan referensi [Doc X | Chunk Y] di poin yang relevan.\n"
                "4. Jika konteks tidak cukup, sebutkan bagian mana yang belum ada."
            )
            temp = min(float(GROQ_TEMPERATURE), 0.3)
        else:
            user_prompt = (
                "Berikut adalah informasi dari database wisata Indonesia yang relevan "
                "dengan pertanyaan user:\n\n"
                f"--- KONTEKS ---\n{context}\n--- AKHIR KONTEKS ---\n\n"
                f"Pertanyaan user: {query}\n\n"
                "Berikan jawaban yang informatif, hangat, dan membantu berdasarkan "
                "konteks di atas. Sertakan referensi [Doc X | Chunk Y] bila perlu. "
                "Jika informasi tidak tersedia di konteks, sampaikan dengan jujur."
            )
            temp = float(GROQ_TEMPERATURE)
        return user_prompt, temp

    def generate(self, query: str, context: str, mode: ModeType = "qa") -> str:
        user_prompt, temp = self._build_prompt(query, context, mode)

        try:
            if self._provider == "gemini" and self._gemini_client is not None:
                from google.genai import types
                response = self._gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=temp,
                        max_output_tokens=int(GROQ_MAX_TOKENS),
                    ),
                )
                return response.text or ""

            if self._provider == "groq" and self._groq_client is not None:
                response = self._groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=int(GROQ_MAX_TOKENS),
                    temperature=temp,
                )
                return response.choices[0].message.content or ""

            return "Terjadi kesalahan saat menghubungi LLM: provider tidak terinisialisasi."
        except Exception as e:
            return f"Terjadi kesalahan saat menghubungi LLM: {str(e)}"

    def summarize(self, query: str, context: str) -> str:
        return self.generate(query=query, context=context, mode="summarize")

    def generate_fallback(
        self,
        query: str,
        results: list[dict],
        mode: ModeType = "qa",
    ) -> str:
        if not results:
            return "Maaf, saya tidak menemukan informasi yang relevan dengan pertanyaan Anda."

        if mode == "summarize":
            bullets = []
            for item in results[:5]:
                text = (item.get("text") or item.get("description") or "").strip()
                first_sentence = re.split(r"(?<=[.!?])\s+", text)[0] if text else ""
                doc_id = item.get("doc_id", "?")
                chunk_id = item.get("chunk_id", "?")
                prov = item.get("province", "Indonesia")
                if first_sentence:
                    bullets.append(f"- ({prov}, [Doc {doc_id} | Chunk {chunk_id}]) {first_sentence}")
            header = f"**Ringkasan Ekstraktif (Fallback) untuk:** \"{query}\"\n"
            return header + "\n".join(bullets)

        parts = [f"Berikut informasi yang saya temukan terkait \"{query}\":\n"]
        for i, doc in enumerate(results, 1):
            if "text" in doc:
                snippet = doc["text"][:240].strip()
                if len(doc["text"]) > 240:
                    snippet += "..."
                parts.append(
                    f"**{i}. {doc.get('province', 'Indonesia')}** "
                    f"[Doc {doc.get('doc_id', '?')} | Chunk {doc.get('chunk_id', '?')} | "
                    f"Score: {doc.get('score', 0.0):.3f}]\n"
                    f"{snippet}\n"
                )
            else:
                parts.append(
                    f"**{i}. {doc.get('destination', 'Destinasi')}** ({doc.get('province', '-')})\n"
                    f"{doc.get('description', '')[:200]}...\n"
                )
        return "\n".join(parts)