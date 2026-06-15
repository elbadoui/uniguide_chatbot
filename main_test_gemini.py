# main_test_gemini.py

from chatbot_engine import UniGuideEngine
from llm_client import UniGuideLLMClient


def main() -> None:
    engine = UniGuideEngine(data_dir="data")
    llm = UniGuideLLMClient()

    print("UniGuide Chatbot avec Gemini")
    print("Tapez 'exit' pour quitter.\n")

    while True:
        user_question = input("Vous: ").strip()

        if user_question.lower() in {"exit", "quit", "q"}:
            print("UniGuide: Au revoir.")
            break

        parsed_query = llm.interpret_question(user_question)

        retrieval_result = engine.search_from_parsed_query(parsed_query)

        final_answer = llm.generate_final_answer(
            user_question=user_question,
            parsed_query=parsed_query,
            retrieval_result=retrieval_result
        )

        print("\nUniGuide:")
        print(final_answer)

        print("\n[debug]")
        print("parsed_query:", parsed_query)
        print(
            "retrieval:",
            {
                "found": retrieval_result.get("found"),
                "source_type": retrieval_result.get("source_type"),
                "source_id": retrieval_result.get("source_id"),
                "confidence": retrieval_result.get("confidence"),
            }
        )
        print("-" * 80)


if __name__ == "__main__":
    main()
