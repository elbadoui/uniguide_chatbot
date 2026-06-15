# uniguide_pipeline.py

from __future__ import annotations

from typing import Any, Dict

from chatbot_engine import UniGuideEngine
from llm_client import UniGuideLLMClient


class UniGuidePipeline:
    """
    Central UniGuide pipeline.

    Reusable by:
    - Streamlit web app
    - future FastAPI backend
    - future Telegram/WhatsApp integrations
    """

    def __init__(self, data_dir: str = "data") -> None:
        self.engine = UniGuideEngine(data_dir=data_dir)
        self.llm = UniGuideLLMClient()

    def chat(self, user_question: str) -> Dict[str, Any]:
        if not user_question or not user_question.strip():
            return {
                "answer": (
                    "Bonjour 👋 Je suis UniGuide. Posez-moi une question sur "
                    "les salles, les services, les horaires ou les procédures."
                ),
                "parsed_query": None,
                "retrieval": None,
                "mode": "empty_input",
            }

        try:
            # 1. Gemini interprets the question
            parsed_query = self.llm.interpret_question(user_question)

            # 2. Local engine searches JSON data
            retrieval_result = self.engine.search_from_parsed_query(parsed_query)

            # 3. Gemini reformulates final answer
            final_answer = self.llm.generate_final_answer(
                user_question=user_question,
                parsed_query=parsed_query,
                retrieval_result=retrieval_result
            )

            return {
                "answer": final_answer,
                "parsed_query": parsed_query,
                "retrieval": retrieval_result,
                "mode": "gemini_pipeline",
            }

        except Exception as error:
            # Fallback: use the local rule-based engine without Gemini
            fallback_result = self.engine.answer(user_question)

            fallback_answer = (
                fallback_result["answer"]
                + "\n\n⚠️ Remarque : le service IA est temporairement indisponible. "
                "J'ai utilisé le moteur local UniGuide à la place."
            )

            return {
                "answer": fallback_answer,
                "parsed_query": None,
                "retrieval": {
                    "found": fallback_result.get("source_type") is not None,
                    "source_type": fallback_result.get("source_type"),
                    "source_id": fallback_result.get("source_id"),
                    "confidence": fallback_result.get("confidence"),
                },
                "mode": "local_fallback",
                "error": str(error),
            }
