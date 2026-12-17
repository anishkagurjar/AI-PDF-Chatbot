import os
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name)


GROQ_KEY = _secret("GROQ_API_KEY")
GOOGLE_KEY = _secret("GOOGLE_API_KEY")

if GROQ_KEY and GOOGLE_KEY:
    # Cloud mode: Groq (chat) + Gemini (embeddings)
    from langchain_groq import ChatGroq
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    CHAT_MODEL = "llama-3.3-70b-versatile"
    llm = ChatGroq(model=CHAT_MODEL, temperature=0.2, api_key=GROQ_KEY)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001", google_api_key=GOOGLE_KEY
    )
else:
    # Local mode: Ollama
    from langchain_ollama import OllamaEmbeddings, OllamaLLM

    CHAT_MODEL = "gemma2:2b"
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    llm = OllamaLLM(model=CHAT_MODEL, temperature=0.2, num_ctx=4096)


def _text(x):
    """Groq returns a message object, Ollama returns a string."""
    return x.content if hasattr(x, "content") else x


splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def build_index(pdf_path, index_path="faiss_index"):
    documents = PyMuPDFLoader(pdf_path).load()
    chunks = splitter.split_documents(documents)
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(index_path)
    return vector_store, len(documents), len(chunks)


def load_index(index_path="faiss_index"):
    return FAISS.load_local(
        index_path, embeddings, allow_dangerous_deserialization=True
    )


def rewrite_question(query, history):
    """Turns a follow-up question into a standalone question."""
    if not history:
        return query

    convo = "\n".join(
        f"{m['role']}: {m['content']}" for m in history[-6:]
    )
    prompt = f"""Given the conversation below and a follow-up question,
rewrite the follow-up as a complete standalone question.
Return only the rewritten question, nothing else.

Conversation:
{convo}

Follow-up question: {query}

Standalone question:"""
    return _text(llm.invoke(prompt)).strip()


def get_answer(query, vector_store, history=None, k=5):
    """Returns (answer_stream, source_chunks)."""
    standalone = rewrite_question(query, history or [])

    results = vector_store.max_marginal_relevance_search(
        standalone, k=k, fetch_k=20
    )

    context = "\n\n".join(
        f"[Page {r.metadata.get('page', 0) + 1}]\n{r.page_content}"
        for r in results
    )

    prompt = f"""You are a helpful assistant that answers questions about a PDF document.

Rules:
- Use ONLY the context below. Do not use outside knowledge.
- Give a clear, complete and well-structured answer. Use bullet points if there are multiple items.
- Mention page numbers like (Page 3) when you use information from them.
- If the answer is not in the context, say: "This information is not available in the PDF."
- Reply in the same language as the question.

Context:
{context}

Question: {standalone}

Answer:"""

    return (_text(chunk) for chunk in llm.stream(prompt)), results