# 📚 AI-Powered PDF Chatbot

Upload any PDF and ask questions about it. Every answer is generated from your document and shows the pages it came from.

![Home](screenshots/home.png)
![Chat](screenshots/chat.png)

## ✨ Features

- 📄 Upload a PDF and chat with it in seconds
- 📌 Answers with referenced page numbers and source passages
- 🧠 Follow-up questions understood using chat history
- 🔎 Smart retrieval using FAISS with MMR for diverse, relevant context
- 👀 Built-in PDF viewer next to the chat
- 🔒 Runs locally with Ollama, so your documents stay on your machine

## 🛠️ Tech Stack

| Part | Tool |
|---|---|
| UI | Streamlit |
| Framework | LangChain |
| LLM | Ollama (`gemma2:2b`) |
| Embeddings | `nomic-embed-text` |
| Vector store | FAISS |
| PDF parsing | PyMuPDF |

## ⚙️ How It Works

1. The PDF is split into overlapping text chunks.
2. Each chunk is converted into an embedding and stored in FAISS.
3. Your question is turned into an embedding and the most relevant chunks are retrieved.
4. The chunks are sent to the LLM as context, and the answer is streamed back with page references.

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/AI-PDF-Chatbot.git
cd AI-PDF-Chatbot

python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt

ollama pull nomic-embed-text
ollama pull gemma2:2b
```

### Run

```bash
streamlit run app.py
```

Open `http://localhost:8501`, upload a PDF from the sidebar, and start asking questions.

## 📁 Project Structure

```
AI-PDF-Chatbot/
├── app.py             # Streamlit interface
├── rag_chain.py       # Indexing and retrieval logic
├── requirements.txt
├── .streamlit/
│   └── config.toml    # Theme
├── data/              # Uploaded PDFs
└── screenshots/
```

## 🔮 Future Improvements

- Support for multiple PDFs
- Hosted version with a cloud LLM
- Export chat history

## 📄 License

MIT