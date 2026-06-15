# llm_client.py

from __future__ import annotations

import json
import os
from typing import Any, Dict

from dotenv import load_dotenv
from google import genai
from google.genai import types


load_dotenv()


class UniGuideLLMClient:
    """
    Gemini LLM layer for UniGuide.

    Role:
    1. Interpret a natural French question into structured JSON.
    2. Reformulate the retrieved UniGuide context into a natural French answer.
    """

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        model = os.getenv("GEMINI_MODEL")

        # Support Streamlit Cloud secrets if available
        try:
            import streamlit as st
            api_key = api_key or st.secrets.get("GEMINI_API_KEY")
            model = model or st.secrets.get("GEMINI_MODEL")
        except Exception:
            pass

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add it to .env locally or Streamlit secrets online."
            )

        self.client = genai.Client(api_key=api_key)
        self.model = model or "gemini-2.5-flash-lite"

    def interpret_question(self, user_question: str) -> Dict[str, Any]:
        """
        Convert a French student question into a structured query
        that chatbot_engine.py can use.
        """

        prompt = f"""
Tu es le module d'interprétation de UniGuide, un chatbot d'orientation universitaire.

Ta tâche:
- Lire la question d'un étudiant en français.
- Comprendre ce que l'étudiant cherche.
- Retourner uniquement un JSON valide.
- Ne réponds pas directement à l'étudiant.

Intentions possibles:
- location: l'étudiant cherche où se trouve une salle, un bureau, un service, un amphi, un laboratoire.
- schedule: l'étudiant cherche un horaire, une ouverture, un planning ou un créneau.
- procedure: l'étudiant demande comment faire une démarche ou obtenir un document.
- service: l'étudiant cherche des informations sur un service, un contact, un email, un téléphone, un responsable.
- faq: question générale liée à UniGuide ou au campus.
- general: question universitaire générale.
- unknown: question non liée à l'université ou trop vague.

Types d'entité possibles:
- room: salle, amphi, laboratoire, bibliothèque, cafétéria, espace étudiant.
- service: scolarité, examens, bibliothèque, stages, support numérique, orientation.
- procedure: inscription, attestation, relevé de notes, convention de stage, réclamation.
- schedule: horaires, ouverture, planning.
- office: bureau administratif.
- department: département académique.
- faq: question fréquente.
- unknown: pas clair.

Retourne exactement ce format JSON:
{{
  "intent": "location | schedule | procedure | service | faq | general | unknown",
  "entity_type": "room | service | procedure | schedule | office | department | faq | unknown",
  "entity_name": "nom précis de ce que l'étudiant cherche, sinon chaîne vide",
  "user_goal": "objectif reformulé de l'étudiant en français",
  "keywords": ["mot clé 1", "mot clé 2", "mot clé 3"],
  "original_question": "question originale"
}}

Question de l'étudiant:
{user_question}
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json"
            )
        )

        text = response.text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {
                "intent": "unknown",
                "entity_type": "unknown",
                "entity_name": "",
                "user_goal": "La question n'a pas pu être interprétée clairement.",
                "keywords": [],
                "original_question": user_question
            }

        return {
            "intent": parsed.get("intent", "unknown"),
            "entity_type": parsed.get("entity_type", "unknown"),
            "entity_name": parsed.get("entity_name", ""),
            "user_goal": parsed.get("user_goal", ""),
            "keywords": parsed.get("keywords", []),
            "original_question": user_question
        }

    def generate_final_answer(
        self,
        user_question: str,
        parsed_query: Dict[str, Any],
        retrieval_result: Dict[str, Any]
    ) -> str:
        """
        Generate the final answer in French using only the retrieved UniGuide context.
        """

        if not retrieval_result.get("found"):
            return (
                "Je n'ai pas trouvé cette information dans les données UniGuide. "
                "Pouvez-vous préciser votre demande ? Par exemple, indiquez le nom du service, "
                "de la salle, du document ou de la procédure que vous cherchez."
            )

        context = retrieval_result.get("context", {})

        prompt = f"""
Tu es UniGuide, un assistant d'orientation universitaire.

Règles obligatoires:
- Réponds uniquement en français.
- Utilise uniquement le contexte UniGuide fourni.
- N'invente jamais une salle, un bâtiment, un horaire, un email, un téléphone ou une procédure.
- Si une information n'existe pas dans le contexte, dis qu'elle n'est pas disponible dans les données UniGuide.
- Réponds de manière claire, naturelle et utile pour un étudiant.
- Ne mentionne pas JSON, moteur de recherche, score, debug ou données internes.

Question originale de l'étudiant:
{user_question}

Interprétation de la question:
{json.dumps(parsed_query, ensure_ascii=False, indent=2)}

Contexte UniGuide trouvé:
{json.dumps(context, ensure_ascii=False, indent=2)}

Rédige maintenant la réponse finale en français.
"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        return response.text.strip()
