# app.py

import streamlit as st

from uniguide_pipeline import UniGuidePipeline


st.set_page_config(
    page_title="UniGuide Chatbot",
    page_icon="🎓",
    layout="centered"
)


@st.cache_resource
def load_pipeline() -> UniGuidePipeline:
    return UniGuidePipeline(data_dir="data")


pipeline = load_pipeline()


st.title("🎓 UniGuide Chatbot")
st.caption("Assistant intelligent pour guider les nouveaux étudiants — version démo")

st.info(
    "Cette version utilise des données synthétiques pour démontrer le fonctionnement "
    "du chatbot. Elle ne représente pas des informations officielles d'une vraie faculté."
)

st.markdown(
    """
Posez une question sur les **salles**, **services**, **horaires**, **documents** ou **procédures**.

Exemples :
- Où se trouve le Service de Scolarité ?
- Je veux une attestation, je dois aller où ?
- Quels sont les horaires de la bibliothèque ?
- Où est la salle B101 ?
"""
)


if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Bonjour 👋 Je suis UniGuide. "
                "Comment puis-je vous aider aujourd'hui ?"
            )
        }
    ]


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_question = st.chat_input("Écrivez votre question ici...")

if user_question:
    st.session_state.messages.append(
        {"role": "user", "content": user_question}
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les données UniGuide..."):
            result = pipeline.chat(user_question)
            answer = result["answer"]

        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
