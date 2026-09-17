"""
LLM Integration: Generate jawaban menggunakan Groq API.
"""
from groq import Groq

from backend.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_MAX_TOKENS,
    GROQ_TEMPERATURE,
    SYSTEM_PROMPT,
)


class LLMGenerator:
    """Generator jawaban menggunakan Groq LLM API."""

    def __init__(self):
        if not GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY tidak ditemukan! "
                "Silakan set di file .env atau environment variable.\n"
                "Daftar gratis di: https://console.groq.com/"
            )
        self._client = Groq(api_key=GROQ_API_KEY)
        self._model = GROQ_MODEL

    def generate(self, query: str, context: str) -> str:
        """
        Generate jawaban berdasarkan query dan konteks dari retriever.

        Args:
            query: Pertanyaan user
            context: Konteks dokumen dari retriever

        Returns:
            Jawaban yang di-generate oleh LLM
        """
        user_prompt = (
            f"Berikut adalah informasi dari database wisata Indonesia yang relevan "
            f"dengan pertanyaan user:\n\n"
            f"--- KONTEKS ---\n{context}\n--- AKHIR KONTEKS ---\n\n"
            f"Pertanyaan user: {query}\n\n"
            f"Berikan jawaban yang informatif, hangat, dan membantu berdasarkan "
            f"konteks di atas. Jika informasi tidak tersedia di konteks, "
            f"sampaikan dengan jujur."
        )

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=GROQ_MAX_TOKENS,
                temperature=GROQ_TEMPERATURE,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Terjadi kesalahan saat menghubungi LLM: {str(e)}"

    def generate_fallback(self, query: str, results: list[dict]) -> str:
        """
        Fallback: Jika LLM gagal, format hasil retrieval secara langsung.

        Args:
            query: Pertanyaan user
            results: Hasil retrieval dari FAISS

        Returns:
            Jawaban formatted dari dokumen retrieval
        """
        if not results:
            return "Maaf, saya tidak menemukan informasi yang relevan dengan pertanyaan Anda."

        parts = [f"Berikut informasi yang saya temukan terkait \"{query}\":\n"]
        for i, doc in enumerate(results, 1):
            parts.append(
                f"**{i}. {doc['destination']}** ({doc['province']})\n"
                f"Tipe: {doc['type']} | {doc['popularity']}\n"
                f"Waktu terbaik: {doc['best_time']}\n"
                f"Tiket: {doc['ticket_range']}\n"
                f"{doc['description'][:200]}...\n"
            )
        return "\n".join(parts)
