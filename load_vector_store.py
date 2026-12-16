from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Load saved FAISS database
vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS database loaded successfully!")

# Search information
query = "What is Machine Learning?"

results = vector_store.similarity_search(
    query,
    k=2
)

print("\nRelevant Information:")

for result in results:
    print(result.page_content)
    print("-------------------")