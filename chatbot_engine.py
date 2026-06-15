# chatbot_engine.py
"""
UniGuide Chatbot Engine
Version: MVP without LLM and without embeddings

Goal:
- Treat user questions in French.
- Search inside local JSON data.
- Return a clear answer in French.
- If the question is unclear or not covered, ask politely for clarification.
- Support future LLM integration through search_from_parsed_query().

Expected folder structure:

project/
│
├── chatbot_engine.py
│
└── data/
    ├── rooms.json
    ├── services.json
    ├── procedures.json
    ├── schedules.json
    └── faq.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------
# 1. Text normalization utilities
# ---------------------------------------------------------------------

FRENCH_STOPWORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "a", "au", "aux",
    "et", "ou", "en", "dans", "sur", "pour", "par", "avec", "sans",
    "je", "tu", "il", "elle", "nous", "vous", "ils", "elles",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
    "ce", "cet", "cette", "ces", "ca", "ça",
    "est", "sont", "etre", "être", "ai", "as", "avez", "ont",
    "me", "moi", "te", "toi", "se", "qui", "que", "quoi", "quel", "quelle",
    "quels", "quelles", "comment", "ou", "où", "quand", "combien",
    "svp", "s il vous plait", "bonjour", "salut", "merci"
}


def normalize_text(text: Any) -> str:
    """
    Convert text to lowercase, remove accents and punctuation.
    Example:
        "Où se trouve la Bibliothèque ?" -> "ou se trouve la bibliotheque"
    """
    if text is None:
        return ""

    text = str(text).lower().strip()

    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")

    text = text.replace("'", " ").replace("’", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text: str) -> List[str]:
    """
    Tokenize normalized text and remove simple French stopwords.
    """
    normalized = normalize_text(text)
    tokens = normalized.split()

    clean_tokens = [
        token for token in tokens
        if token not in FRENCH_STOPWORDS and len(token) > 1
    ]

    return clean_tokens


def extract_codes(text: str) -> List[str]:
    """
    Extract room/lab codes like B101, C001, A102, C102, etc.
    """
    text = normalize_text(text).upper()
    return re.findall(r"\b[A-Z]{1,2}\d{2,3}\b", text)


# ---------------------------------------------------------------------
# 2. JSON loading
# ---------------------------------------------------------------------

def load_json_file(path: Path) -> List[Dict[str, Any]]:
    """
    Load a JSON file safely.
    The expected structure is a list of dictionaries.
    """
    if not path.exists():
        print(f"[WARNING] File not found: {path}")
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        print(f"[WARNING] Expected a list in {path.name}, got {type(data)}.")
        return []

    except json.JSONDecodeError as error:
        print(f"[ERROR] Invalid JSON in {path.name}: {error}")
        return []


# ---------------------------------------------------------------------
# 3. Main chatbot engine
# ---------------------------------------------------------------------

class UniGuideEngine:
    """
    Rule-based chatbot engine for UniGuide.
    """

    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)

        self.rooms = load_json_file(self.data_dir / "rooms.json")
        self.services = load_json_file(self.data_dir / "services.json")
        self.procedures = load_json_file(self.data_dir / "procedures.json")
        self.schedules = load_json_file(self.data_dir / "schedules.json")
        self.faq = load_json_file(self.data_dir / "faq.json")

        self.all_data = {
            "faq": self.faq,
            "rooms": self.rooms,
            "services": self.services,
            "procedures": self.procedures,
            "schedules": self.schedules,
        }

    # -----------------------------------------------------------------
    # Intent detection
    # -----------------------------------------------------------------

    def detect_intent(self, question: str) -> str:
        """
        Detect what the user is probably looking for.

        Possible intents:
        - location
        - schedule
        - procedure
        - service
        - general
        - unknown
        """
        q = normalize_text(question)
        tokens = set(tokenize(q))

        location_words = {
            "ou", "trouve", "situe", "localisation", "direction", "aller",
            "salle", "amphi", "amphitheatre", "laboratoire", "lab",
            "bibliotheque", "cafeteria", "batiment", "bureau"
        }

        schedule_words = {
            "horaire", "horaires", "ouvert", "ouverte", "ouvrir", "ferme",
            "fermee", "quand", "heure", "temps", "disponible", "creneau",
            "planning"
        }

        procedure_words = {
            "comment", "procedure", "demande", "demander", "obtenir",
            "document", "documents", "dossier", "pieces", "inscription",
            "reinscription", "attestation", "releve", "convention",
            "stage", "reclamation", "carte"
        }

        service_words = {
            "service", "bureau", "departement", "contact", "email",
            "telephone", "responsable", "scolarite", "examens",
            "support", "orientation", "administration"
        }

        if extract_codes(question):
            return "location"

        if tokens & schedule_words:
            return "schedule"

        if tokens & procedure_words:
            return "procedure"

        if tokens & location_words:
            return "location"

        if tokens & service_words:
            return "service"

        if len(tokens) >= 2:
            return "general"

        return "unknown"

    # -----------------------------------------------------------------
    # Search helpers
    # -----------------------------------------------------------------

    def item_to_searchable_text(self, item: Dict[str, Any]) -> str:
        """
        Convert an item dictionary into searchable text.
        Handles strings, lists and nested values.
        """
        parts: List[str] = []

        important_fields = [
            "id", "name", "title", "question", "answer",
            "type", "category", "description_fr", "description_en",
            "building", "floor", "zone", "department",
            "directions_fr", "directions_en",
            "opening_hours", "opening_days",
            "keywords", "common_questions",
            "required_documents", "steps", "documents_handled"
        ]

        for field in important_fields:
            value = item.get(field)

            if isinstance(value, str):
                parts.append(value)

            elif isinstance(value, list):
                for element in value:
                    parts.append(str(element))

            elif value is not None:
                parts.append(str(value))

        return normalize_text(" ".join(parts))

    def score_item(self, question: str, item: Dict[str, Any]) -> int:
        """
        Score an item according to how well it matches the question.
        Higher score = better match.
        """
        q_norm = normalize_text(question)
        q_tokens = set(tokenize(question))
        item_text = self.item_to_searchable_text(item)
        item_tokens = set(tokenize(item_text))

        score = 0

        # 1. Exact match with name/title/question/id is strong.
        for field in ["name", "title", "question", "id"]:
            value = normalize_text(item.get(field, ""))
            if value and value in q_norm:
                score += 20

        # 2. Room/lab code match is very strong.
        question_codes = extract_codes(question)
        item_text_upper = item_text.upper()

        for code in question_codes:
            if code in item_text_upper:
                score += 25

        # 3. Keyword match.
        keywords = item.get("keywords", [])

        if isinstance(keywords, list):
            for keyword in keywords:
                keyword_norm = normalize_text(keyword)

                if keyword_norm and keyword_norm in q_norm:
                    score += 10

                keyword_tokens = set(tokenize(keyword_norm))

                if keyword_tokens and keyword_tokens & q_tokens:
                    score += 4

        # 4. Token overlap.
        common_tokens = q_tokens & item_tokens
        score += len(common_tokens) * 3

        # 5. FAQ question similarity.
        if "question" in item:
            faq_tokens = set(tokenize(item.get("question", "")))
            overlap = q_tokens & faq_tokens
            score += len(overlap) * 4

        return score

    def search_dataset(
        self,
        question: str,
        dataset: List[Dict[str, Any]],
        min_score: int = 6
    ) -> List[Tuple[Dict[str, Any], int]]:
        """
        Search inside one dataset and return sorted matches.
        """
        results = []

        for item in dataset:
            score = self.score_item(question, item)

            if score >= min_score:
                results.append((item, score))

        results.sort(key=lambda pair: pair[1], reverse=True)
        return results

    def find_by_id(
        self,
        dataset_name: str,
        item_id: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """
        Find an item by ID in a specific dataset.
        """
        if not item_id:
            return None

        dataset = self.all_data.get(dataset_name, [])

        for item in dataset:
            if item.get("id") == item_id:
                return item

        return None

    # -----------------------------------------------------------------
    # Parsed query support for future LLM integration
    # -----------------------------------------------------------------

    def get_search_plan_from_parsed_query(
        self,
        parsed_query: Dict[str, Any]
    ) -> List[Tuple[str, List[Dict[str, Any]]]]:
        """
        Decide which JSON files to search based on the LLM parsed query.

        Expected parsed_query fields:
        - intent: location, schedule, procedure, service, faq, general, unknown
        - entity_type: room, service, procedure, schedule, faq, unknown
        """

        intent = normalize_text(parsed_query.get("intent", "unknown"))
        entity_type = normalize_text(parsed_query.get("entity_type", "unknown"))

        # Entity type has priority because it is more precise.
        if entity_type in {
            "room", "salle", "amphi", "amphitheater",
            "laboratory", "laboratoire", "lab", "bureau"
        }:
            return [
                ("rooms", self.rooms),
                ("services", self.services),
                ("faq", self.faq),
            ]

        if entity_type in {"service", "office", "department", "departement"}:
            return [
                ("services", self.services),
                ("rooms", self.rooms),
                ("faq", self.faq),
            ]

        if entity_type in {"procedure", "document", "request", "demande"}:
            return [
                ("procedures", self.procedures),
                ("faq", self.faq),
                ("services", self.services),
            ]

        if entity_type in {"schedule", "horaire", "planning"}:
            return [
                ("schedules", self.schedules),
                ("services", self.services),
                ("rooms", self.rooms),
                ("faq", self.faq),
            ]

        if entity_type == "faq":
            return [
                ("faq", self.faq),
                ("procedures", self.procedures),
                ("services", self.services),
                ("rooms", self.rooms),
                ("schedules", self.schedules),
            ]

        # If entity_type is not clear, use intent.
        if intent == "location":
            return [
                ("rooms", self.rooms),
                ("services", self.services),
                ("faq", self.faq),
            ]

        if intent == "schedule":
            return [
                ("schedules", self.schedules),
                ("services", self.services),
                ("rooms", self.rooms),
                ("faq", self.faq),
            ]

        if intent == "procedure":
            return [
                ("procedures", self.procedures),
                ("faq", self.faq),
                ("services", self.services),
            ]

        if intent == "service":
            return [
                ("services", self.services),
                ("rooms", self.rooms),
                ("faq", self.faq),
            ]

        # General fallback: search everything.
        return [
            ("faq", self.faq),
            ("rooms", self.rooms),
            ("services", self.services),
            ("procedures", self.procedures),
            ("schedules", self.schedules),
        ]

    def build_search_text_from_parsed_query(
        self,
        parsed_query: Dict[str, Any]
    ) -> str:
        """
        Build a clean search query from the LLM parsed output.
        This is better than searching only the original user question.
        """

        parts = []

        for field in ["entity_name", "user_goal", "intent", "entity_type"]:
            value = parsed_query.get(field)
            if value:
                parts.append(str(value))

        keywords = parsed_query.get("keywords", [])

        if isinstance(keywords, list):
            parts.extend(str(keyword) for keyword in keywords)

        original_question = parsed_query.get("original_question")

        if original_question:
            parts.append(str(original_question))

        return " ".join(parts).strip()

    def format_item_as_context(
        self,
        dataset_name: str,
        item: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Convert the found JSON item into a clean context object for the LLM.
        The LLM will use this context to write the final answer in French.
        """

        if dataset_name == "faq":
            draft_answer = self.format_faq_answer(item)

        elif dataset_name == "rooms":
            draft_answer = self.format_room_answer(item)

        elif dataset_name == "services":
            draft_answer = self.format_service_answer(item)

        elif dataset_name == "procedures":
            draft_answer = self.format_procedure_answer(item)

        elif dataset_name == "schedules":
            draft_answer = self.format_schedule_answer(item)

        else:
            draft_answer = self.fallback_answer()

        return {
            "source_type": dataset_name,
            "source_id": item.get("id"),
            "item_name": item.get("name") or item.get("title") or item.get("question"),
            "raw_item": item,
            "draft_answer": draft_answer
        }

    def search_from_parsed_query(
        self,
        parsed_query: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Search UniGuide JSON data using a structured query produced by the LLM.

        Input example:
        {
            "intent": "location",
            "entity_type": "service",
            "entity_name": "Service de Scolarité",
            "user_goal": "L'étudiant veut savoir où se trouve le Service de Scolarité.",
            "keywords": ["scolarité", "inscription"]
        }

        Output:
        {
            "found": True,
            "intent": "location",
            "source_type": "services",
            "source_id": "service_scolarite",
            "confidence": 45,
            "context": {...}
        }
        """

        if not isinstance(parsed_query, dict):
            return {
                "found": False,
                "intent": "unknown",
                "source_type": None,
                "source_id": None,
                "confidence": 0,
                "context": None,
                "candidates": [],
                "message": "La requête structurée est invalide."
            }

        intent = parsed_query.get("intent", "unknown")
        search_text = self.build_search_text_from_parsed_query(parsed_query)

        if not search_text:
            return {
                "found": False,
                "intent": intent,
                "source_type": None,
                "source_id": None,
                "confidence": 0,
                "context": None,
                "candidates": [],
                "message": "La requête ne contient pas assez d'informations pour effectuer une recherche."
            }

        search_plan = self.get_search_plan_from_parsed_query(parsed_query)
        all_matches: List[Tuple[str, Dict[str, Any], int]] = []

        for dataset_name, dataset in search_plan:
            matches = self.search_dataset(search_text, dataset, min_score=4)

            for item, score in matches:
                all_matches.append((dataset_name, item, score))

        unique_matches: Dict[Tuple[str, str], Tuple[str, Dict[str, Any], int]] = {}

        for dataset_name, item, score in all_matches:
            item_id = item.get("id", "unknown")
            key = (dataset_name, item_id)

            if key not in unique_matches or score > unique_matches[key][2]:
                unique_matches[key] = (dataset_name, item, score)

        sorted_matches = sorted(
            unique_matches.values(),
            key=lambda match: match[2],
            reverse=True
        )

        if not sorted_matches:
            return {
                "found": False,
                "intent": intent,
                "source_type": None,
                "source_id": None,
                "confidence": 0,
                "context": None,
                "candidates": [],
                "message": "Je n'ai pas trouvé d'information correspondante dans les données UniGuide."
            }

        best_dataset, best_item, best_score = sorted_matches[0]

        if best_score < 6:
            return {
                "found": False,
                "intent": intent,
                "source_type": None,
                "source_id": None,
                "confidence": best_score,
                "context": None,
                "candidates": [],
                "message": (
                    "L'information trouvée n'est pas assez fiable. "
                    "L'utilisateur doit préciser sa demande."
                )
            }

        context = self.format_item_as_context(best_dataset, best_item)

        candidates = []

        for dataset_name, item, score in sorted_matches[:5]:
            candidates.append({
                "source_type": dataset_name,
                "source_id": item.get("id"),
                "label": (
                    item.get("name")
                    or item.get("title")
                    or item.get("question")
                    or item.get("id")
                ),
                "score": score
            })

        return {
            "found": True,
            "intent": intent,
            "source_type": best_dataset,
            "source_id": best_item.get("id"),
            "confidence": best_score,
            "context": context,
            "candidates": candidates
        }

    # -----------------------------------------------------------------
    # Answer formatters
    # -----------------------------------------------------------------

    def format_faq_answer(self, item: Dict[str, Any]) -> str:
        return item.get(
            "answer",
            "J'ai trouvé une question similaire, mais la réponse n'est pas disponible."
        )

    def format_room_answer(self, item: Dict[str, Any]) -> str:
        name = item.get("name", "Cette salle")
        building = item.get("building", "bâtiment non précisé")
        floor = item.get("floor", "étage non précisé")
        directions = item.get("directions_fr")
        landmarks = item.get("landmarks", [])
        accessibility = item.get("accessibility")

        answer = f"{name} se trouve dans le {building}, au {floor}."

        if directions:
            answer += f"\n\nItinéraire : {directions}"

        if landmarks:
            answer += f"\n\nRepères proches : {', '.join(landmarks)}."

        if accessibility:
            answer += f"\n\nAccessibilité : {accessibility}."

        return answer

    def format_service_answer(self, item: Dict[str, Any]) -> str:
        name = item.get("name", "Ce service")
        description = item.get("description_fr", "Description non disponible.")
        building = item.get("building", "bâtiment non précisé")
        floor = item.get("floor", "étage non précisé")
        opening_days = item.get("opening_days", [])
        opening_hours = item.get("opening_hours")
        break_time = item.get("break_time")
        email = item.get("contact_email")
        phone = item.get("phone")
        documents = item.get("documents_handled", [])

        answer = f"{name}\n\n{description}"
        answer += f"\n\nLocalisation : {building}, {floor}."

        if opening_days and opening_hours:
            answer += f"\n\nHoraires : {', '.join(opening_days)} de {opening_hours}."

        if break_time:
            answer += f"\nPause : {break_time}."

        if email:
            answer += f"\n\nEmail : {email}"

        if phone:
            answer += f"\nTéléphone : {phone}"

        if documents:
            answer += "\n\nDocuments ou demandes traités :"
            for doc in documents:
                answer += f"\n- {doc}"

        return answer

    def format_procedure_answer(self, item: Dict[str, Any]) -> str:
        title = item.get("title", "Procédure")
        description = item.get("description_fr", "Description non disponible.")
        required_documents = item.get("required_documents", [])
        steps = item.get("steps", [])
        processing_time = item.get("processing_time")
        fees = item.get("fees")
        deadline = item.get("deadline")
        service_id = item.get("service_id")

        service = self.find_by_id("services", service_id)
        service_name = service.get("name") if service else service_id

        answer = f"{title}\n\n{description}"

        if service_name:
            answer += f"\n\nService concerné : {service_name}."

        if required_documents:
            answer += "\n\nDocuments nécessaires :"
            for doc in required_documents:
                answer += f"\n- {doc}"

        if steps:
            answer += "\n\nÉtapes à suivre :"
            for index, step in enumerate(steps, start=1):
                answer += f"\n{index}. {step}"

        if processing_time:
            answer += f"\n\nDélai de traitement : {processing_time}."

        if fees:
            answer += f"\nFrais : {fees}."

        if deadline:
            answer += f"\nDate limite : {deadline}."

        return answer

    def format_schedule_answer(self, item: Dict[str, Any]) -> str:
        name = item.get("name", "Horaire")
        days = item.get("days", [])
        start_time = item.get("start_time")
        end_time = item.get("end_time")
        break_time = item.get("break_time")
        exceptions = item.get("exceptions")

        answer = f"{name}"

        if days and start_time and end_time:
            answer += f"\n\nOuvert : {', '.join(days)} de {start_time} à {end_time}."

        if break_time:
            answer += f"\nPause : {break_time}."

        if exceptions:
            answer += f"\n\nRemarque : {exceptions}"

        return answer

    def fallback_answer(self) -> str:
        """
        Polite answer when the bot does not understand or has no data.
        """
        return (
            "Je n'ai pas bien compris votre question ou je n'ai pas encore cette information "
            "dans les données UniGuide.\n\n"
            "Pouvez-vous préciser votre demande ? Par exemple :\n"
            "- Où se trouve la salle B101 ?\n"
            "- Quels sont les horaires de la bibliothèque ?\n"
            "- Comment demander une attestation de scolarité ?\n"
            "- Où se trouve le Service de Scolarité ?"
        )

    def ambiguous_answer(self, matches: List[Tuple[str, Dict[str, Any], int]]) -> str:
        """
        If several results are close, ask the user to clarify.
        """
        answer = (
            "J'ai trouvé plusieurs informations possibles. "
            "Pouvez-vous préciser laquelle vous cherchez ?\n"
        )

        for dataset_name, item, score in matches[:4]:
            label = (
                item.get("name")
                or item.get("title")
                or item.get("question")
                or item.get("id")
                or "Résultat"
            )
            answer += f"\n- {label}"

        return answer

    # -----------------------------------------------------------------
    # Main public method for rule-based use without LLM
    # -----------------------------------------------------------------

    def answer(self, question: str) -> Dict[str, Any]:
        """
        Main method used by the interface without LLM.

        Returns:
        {
            "answer": "...",
            "intent": "...",
            "source_type": "...",
            "source_id": "...",
            "confidence": ...
        }
        """
        if not question or not question.strip():
            return {
                "answer": self.fallback_answer(),
                "intent": "unknown",
                "source_type": None,
                "source_id": None,
                "confidence": 0
            }

        intent = self.detect_intent(question)

        faq_matches = self.search_dataset(question, self.faq, min_score=8)

        if intent == "location":
            search_plan = [
                ("rooms", self.rooms),
                ("services", self.services),
                ("faq", self.faq)
            ]

        elif intent == "schedule":
            search_plan = [
                ("schedules", self.schedules),
                ("services", self.services),
                ("faq", self.faq)
            ]

        elif intent == "procedure":
            search_plan = [
                ("procedures", self.procedures),
                ("faq", self.faq),
                ("services", self.services)
            ]

        elif intent == "service":
            search_plan = [
                ("services", self.services),
                ("rooms", self.rooms),
                ("faq", self.faq)
            ]

        else:
            search_plan = [
                ("faq", self.faq),
                ("rooms", self.rooms),
                ("services", self.services),
                ("procedures", self.procedures),
                ("schedules", self.schedules)
            ]

        all_matches: List[Tuple[str, Dict[str, Any], int]] = []

        for item, score in faq_matches:
            all_matches.append(("faq", item, score))

        for dataset_name, dataset in search_plan:
            matches = self.search_dataset(question, dataset, min_score=6)

            for item, score in matches:
                all_matches.append((dataset_name, item, score))

        unique_matches: Dict[Tuple[str, str], Tuple[str, Dict[str, Any], int]] = {}

        for dataset_name, item, score in all_matches:
            item_id = item.get("id", "unknown")
            key = (dataset_name, item_id)

            if key not in unique_matches or score > unique_matches[key][2]:
                unique_matches[key] = (dataset_name, item, score)

        sorted_matches = sorted(
            unique_matches.values(),
            key=lambda match: match[2],
            reverse=True
        )

        if not sorted_matches:
            return {
                "answer": self.fallback_answer(),
                "intent": intent,
                "source_type": None,
                "source_id": None,
                "confidence": 0
            }

        best_dataset, best_item, best_score = sorted_matches[0]

        if best_score < 8:
            return {
                "answer": self.fallback_answer(),
                "intent": intent,
                "source_type": None,
                "source_id": None,
                "confidence": best_score
            }

        if len(sorted_matches) >= 2:
            second_score = sorted_matches[1][2]

            if best_score - second_score <= 2 and best_score < 25:
                return {
                    "answer": self.ambiguous_answer(sorted_matches),
                    "intent": intent,
                    "source_type": "multiple",
                    "source_id": None,
                    "confidence": best_score
                }

        if best_dataset == "faq":
            final_answer = self.format_faq_answer(best_item)

        elif best_dataset == "rooms":
            final_answer = self.format_room_answer(best_item)

        elif best_dataset == "services":
            final_answer = self.format_service_answer(best_item)

        elif best_dataset == "procedures":
            final_answer = self.format_procedure_answer(best_item)

        elif best_dataset == "schedules":
            final_answer = self.format_schedule_answer(best_item)

        else:
            final_answer = self.fallback_answer()

        return {
            "answer": final_answer,
            "intent": intent,
            "source_type": best_dataset,
            "source_id": best_item.get("id"),
            "confidence": best_score
        }


# ---------------------------------------------------------------------
# 4. Quick local test
# ---------------------------------------------------------------------

if __name__ == "__main__":
    engine = UniGuideEngine(data_dir="data")

    test_parsed_query = {
        "intent": "location",
        "entity_type": "service",
        "entity_name": "Service de Scolarité",
        "user_goal": "L'étudiant veut savoir où se trouve le Service de Scolarité.",
        "keywords": ["scolarité", "service de scolarité", "inscription"],
        "original_question": "Où se trouve le Service de Scolarité ?"
    }

    test_result = engine.search_from_parsed_query(test_parsed_query)

    print("\n[TEST parsed query]")
    print("found:", test_result["found"])
    print("source_type:", test_result["source_type"])
    print("source_id:", test_result["source_id"])
    print("confidence:", test_result["confidence"])

    if test_result["context"]:
        print("\nDraft answer:")
        print(test_result["context"]["draft_answer"])

    print("\nUniGuide Chatbot — test local")
    print("Tapez 'exit' pour quitter.\n")

    while True:
        user_question = input("Vous: ")

        if user_question.lower().strip() in {"exit", "quit", "q"}:
            print("UniGuide: Au revoir.")
            break

        result = engine.answer(user_question)

        print("\nUniGuide:")
        print(result["answer"])
        print(
            f"\n[debug] intent={result['intent']} | "
            f"source={result['source_type']} | "
            f"id={result['source_id']} | "
            f"score={result['confidence']}"
        )
        print("-" * 80)
