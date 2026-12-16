from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings

from pdf_processor import extract_text_from_pdf
from text_chunker import split_text

# Step 1: Load PDF
pdf_path = "data/sample.pdf"
text = extract_text_from_pdf(pdf_path)

# Step 2: Split text into chunks
chunks = split_text(text)

print("Total chunks:", len(chunks))

# Step 3: Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Step 4: Create FAISS database
vector_store = FAISS.from_texts(
    chunks,
    embedding=embeddings
)

print("PDF successfully stored in FAISS!")
# Step 5: Search relevant information
query = "What is Python?"

results = vector_store.similarity_search(
    query,
    k=2
)

print("\nRelevant Information:")

for result in results:
    print(result.page_content)
    print("-------------------")
    # Step 6: Save FAISS database
vector_store.save_local("faiss_index")

print("FAISS database saved successfully!")