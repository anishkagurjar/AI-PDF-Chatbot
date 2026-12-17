import os
import time
import streamlit as st

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# API KEY CONFIGURATION

def _secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


GROQ_KEY = _secret("GROQ_API_KEY")
GOOGLE_KEY = _secret("GOOGLE_API_KEY")


# CLOUD AND LOCAL MODEL SETUP

if GROQ_KEY and GOOGLE_KEY:

    from langchain_groq import ChatGroq
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    CHAT_MODEL = "openai/gpt-oss-120b"

    llm = ChatGroq(
        model=CHAT_MODEL,
        temperature=0.2,
        api_key=GROQ_KEY
    )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=GOOGLE_KEY
    )

    CLOUD = True

else:

    from langchain_ollama import OllamaEmbeddings, OllamaLLM

    CHAT_MODEL = "gemma2:2b"

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    llm = OllamaLLM(
        model=CHAT_MODEL,
        temperature=0.2,
        num_ctx=4096
    )

    CLOUD = False


# TEXT HELPER

def _text(x):
    return x.content if hasattr(x, "content") else str(x)


# TEXT SPLITTER

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

MAX_CHUNKS_CLOUD = 300


# BUILD FAISS VECTOR DATABASE

def build_index(pdf_path, index_path="faiss_index"):

    documents = PyMuPDFLoader(pdf_path).load()

    if not documents:
        raise ValueError("No text found in PDF.")

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("Unable to create text chunks.")

    if CLOUD:

        chunks = chunks[:MAX_CHUNKS_CLOUD]

        batch_size = 20
        vector_store = None

        for i in range(0, len(chunks), batch_size):

            batch = chunks[i:i + batch_size]

            for attempt in range(4):

                try:

                    if vector_store is None:
                        vector_store = FAISS.from_documents(
                            batch, embeddings
                        )
                    else:
                        vector_store.add_documents(batch)

                    break

                except Exception:

                    if attempt == 3:
                        raise

                    time.sleep(10 * (attempt + 1))

            time.sleep(4)

    else:

        vector_store = FAISS.from_documents(
            chunks, embeddings
        )

    try:
        vector_store.save_local(index_path)
    except Exception:
        pass

    return vector_store, len(documents), len(chunks)


# LOAD FAISS DATABASE

def load_index(index_path="faiss_index"):

    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )


# REWRITE FOLLOW-UP QUESTIONS

def rewrite_question(query, history):

    if not history:
        return query

    convo = "\n".join(
        f"{m['role']}: {m['content']}"
        for m in history[-6:]
    )

    prompt = f"""
Rewrite the follow-up question into a complete
standalone question using the conversation history.

Return only the rewritten question.

Conversation:
{convo}

Follow-up question:
{query}

Standalone question:
"""

    return _text(llm.invoke(prompt)).strip()


# GENERATE ANSWER FROM PDF

def get_answer(query, vector_store, history=None, k=5):

    standalone = rewrite_question(
        query,
        history or []
    )

    results = vector_store.max_marginal_relevance_search(
        standalone,
        k=k,
        fetch_k=20
    )

    if not results:

        return iter([
            "This information is not available in the PDF."
        ]), results

    context = "\n\n".join(
        f"[Page {r.metadata.get('page', 0) + 1}]\n{r.page_content}"
        for r in results
    )

    prompt = f"""
You are an intelligent AI PDF assistant.

Answer the user's question using ONLY the PDF context.

RULES:

1. Do not use outside knowledge.
2. Give clear and easy-to-understand answers.
3. Use bullet points when required.
4. Mention page numbers wherever possible.
5. If information is unavailable, say:
   "This information is not available in the PDF."
6. Reply in the same language as the question.

PDF CONTEXT:

{context}

USER QUESTION:

{standalone}

ANSWER:
"""

    def answer_stream():

        for attempt in range(3):

            try:

                for chunk in llm.stream(prompt):

                    text = _text(chunk)

                    if text:
                        yield text

                return

            except Exception:

                if attempt == 2:
                    raise

                time.sleep(2 * (attempt + 1))

    return answer_stream(), results
