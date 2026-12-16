from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, OllamaLLM

CHAT_MODEL = "gemma2:2b"   # baad me upgrade karenge

embeddings = OllamaEmbeddings(model="nomic-embed-text")
llm = OllamaLLM(model=CHAT_MODEL, temperature=0.2, num_ctx=4096)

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
    """Follow-up question ko standalone question bana deta hai."""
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
    return llm.invoke(prompt).strip()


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

    return llm.stream(prompt), results