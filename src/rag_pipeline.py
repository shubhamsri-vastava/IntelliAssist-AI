
import os
import re

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from src.vector_store import search_chunks
from src.llm_utils import extract_text


# -----------------------------------------
# 1. LOAD ENVIRONMENT VARIABLES
# -----------------------------------------

load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def _setting(name, default=None):
    value = os.getenv(name)
    if value:
        return value
    import streamlit as st
    from streamlit.errors import StreamlitSecretNotFoundError
    try:
        value = st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return default
    return value or default


def has_api_key():
    return bool(_setting("GOOGLE_API_KEY"))


# -----------------------------------------
# 2. INITIALISE GEMINI MODEL
# -----------------------------------------

def get_llm():
    """Create the Gemini client only when a request needs it."""
    api_key = _setting("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Configure it in .env or deployment secrets.")
    return ChatGoogleGenerativeAI(
        model=_setting("GEMINI_MODEL", GEMINI_MODEL),
        google_api_key=api_key,
        temperature=0.2,
        max_retries=2,
    )


# -----------------------------------------
# 3. CLEAN GEMINI RESPONSE
# -----------------------------------------

extract_answer = extract_text


# -----------------------------------------
# 4. GENERATE RAG ANSWER
# -----------------------------------------

def generate_answer(question, chat_history=None, document_ids=None):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    # Step 1: Retrieve relevant document chunks
    results = search_chunks(question, top_k=4, document_ids=document_ids)

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not documents:
        return {
            "answer": (
                "I could not find relevant information "
                "in your indexed documents. "
                "Please try another question."
            ),
            "sources": []
        }

    # Step 2: Prepare document context
    context_parts = []
    sources = []

    for index, document in enumerate(documents):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else {}
        )

        distance = (
            distances[index]
            if index < len(distances)
            else None
        )

        file_name = metadata.get(
            "file_name", "Unknown document"
        )

        page_number = metadata.get(
            "page_number", "Unknown"
        )

        context_parts.append(
            f"""
Source {index + 1}
Document: {file_name}
Page: {page_number}

Content:
{document}
"""
        )

        sources.append({
            "source_number": index + 1,
            "file_name": file_name,
            "page_number": page_number,
            "distance": distance,
            "excerpt": document,
        })

    context = "\n\n".join(context_parts)

    # Step 3: Prepare conversation history
    history_text = ""

    if chat_history:

        recent_history = chat_history[-6:]

        for message in recent_history:

            role = message.get("role", "user")
            content = message.get("content", "")

            history_text += (
                f"{role.upper()}: {content}\n"
            )

    # Step 4: Build the RAG prompt
    prompt = f"""
You are IntelliAssist AI, a professional
Smart Document AI Assistant.

Your task is to answer questions using the
provided document context.

STRICT INSTRUCTIONS:

1. Use the provided document context as your
   primary source of information.
2. Do not invent facts or information.
3. If the answer is not present in the context,
   clearly say that you could not find it.
4. Explain answers in simple, clear language.
5. Use headings or bullet points when useful.
6. Mention source numbers when appropriate.
7. Cite factual claims using only exact labels such as [Source 1], and only when the passage supports that claim.
8. Maintain context from the conversation history, but use retrieved passages for factual claims.

CONVERSATION HISTORY:
{history_text}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear and helpful answer.
"""

    # Step 5: Generate answer using Gemini
    response = get_llm().invoke(prompt)

    answer = extract_answer(response)
    if not answer:
        raise ValueError("Gemini returned an empty text response.")

    # Source labels are only valid when they point at a passage included above.
    valid_source_numbers = {source["source_number"] for source in sources}
    answer = re.sub(
        r"\[Source\s+(\d+)\]",
        lambda match: match.group(0)
        if int(match.group(1)) in valid_source_numbers
        else "",
        answer,
        flags=re.IGNORECASE,
    )
    answer = re.sub(r"\s+([,.;])", r"\1", answer)

    # Retrieved passages are not citations when the model has abstained. Do not
    # label irrelevant retrieval context as sources used for an unsupported answer.
    if re.search(
        r"\b(?:could not find|couldn't find|cannot find|can't find|unable to find)"
        r"\b.{0,120}\b(?:answer|information|detail|evidence|fact)\b",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        sources = []

    # Step 6: Return answer and citations
    return {
        "answer": answer,
        "sources": sources
    }
