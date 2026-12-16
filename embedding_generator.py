from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

text = "Python is a programming language."

vector = embeddings.embed_query(text)

print("Generated Embedding:")
print(vector)

print("Vector Length:", len(vector))