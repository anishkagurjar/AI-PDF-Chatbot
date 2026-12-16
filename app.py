import os
import base64
import streamlit as st
from rag_chain import build_index, get_answer

# ---------- Page config ----------
st.set_page_config(
    page_title="AI PDF Chatbot",
    page_icon="🤖",
    layout="wide",
)

# ---------- Custom CSS (mint green + white theme) ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --mint-bg: #DDF3EA;
    --mint: #7BD3B5;
    --mint-deep: #3DB892;
    --mint-soft: #C9EDDF;
    --ink: #111827;
    --muted: #4B5563;
    --white: #FFFFFF;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif;
    color: var(--ink);
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(255,255,255,0.75) 0, rgba(255,255,255,0) 28%),
        radial-gradient(circle at 92% 22%, rgba(123,211,181,0.35) 0, rgba(123,211,181,0) 30%),
        radial-gradient(circle at 80% 95%, rgba(255,255,255,0.8) 0, rgba(255,255,255,0) 35%),
        var(--mint-bg);
}

header[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { padding-top: 1.8rem; max-width: 1000px; }

/* Top pill + title */
.pill {
    display: inline-block;
    padding: 0.35rem 1.3rem;
    border-radius: 999px;
    background: var(--white);
    border: 1.5px solid var(--mint);
    font-weight: 700;
    font-size: 0.9rem;
    color: var(--ink);
    box-shadow: 0 2px 8px rgba(61,184,146,0.15);
}
.title-wrap { text-align: center; margin: 0.8rem 0 1.4rem 0; }
.title-wrap h1 {
    font-size: 3rem; font-weight: 800; letter-spacing: -0.03em;
    margin: 0.7rem 0 0.2rem 0; padding: 0; color: var(--ink); line-height: 1.1;
}
.title-wrap p { font-size: 1.15rem; font-weight: 500; color: var(--muted); margin: 0; }

/* Robot card (empty state) */
.empty-card {
    background: var(--white);
    border-radius: 24px;
    padding: 1.8rem 1.5rem;
    text-align: center;
    box-shadow: 0 10px 30px rgba(61,184,146,0.18);
    margin: 0.5rem 0 1.2rem 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--mint-soft);
    border-right: 1px solid rgba(61,184,146,0.25);
}
.brand { font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em; color: var(--ink); }
.brand-sub { font-size: 0.88rem; color: var(--muted); margin-bottom: 0.9rem; font-weight: 500; }

.doc-chip {
    background: var(--white);
    border-radius: 14px;
    padding: 0.6rem 0.8rem;
    margin-top: 0.7rem;
    border: 1.5px solid var(--mint);
    box-shadow: 0 3px 10px rgba(61,184,146,0.15);
}
.doc-chip .name { font-weight: 700; font-size: 0.88rem; word-break: break-word; }
.doc-chip .meta { font-size: 0.74rem; color: var(--muted); margin-top: 0.1rem; font-weight: 500; }

[data-testid="stFileUploader"] section {
    background: var(--white);
    border-radius: 16px;
    border: 1.5px dashed var(--mint-deep);
}

/* Buttons */
.stButton > button {
    background: var(--mint);
    color: var(--ink);
    font-weight: 700;
    border: none;
    border-radius: 14px;
    padding: 0.7rem 0.8rem;
    box-shadow: 0 4px 10px rgba(61,184,146,0.25);
    transition: all 0.15s ease;
}
.stButton > button:hover {
    background: var(--mint-deep);
    color: var(--white);
    transform: translateY(-1px);
}
.stButton > button:disabled {
    background: var(--mint);
    color: var(--ink);
    opacity: 0.75;
}

/* Tabs */
button[data-baseweb="tab"] { font-weight: 700; font-size: 1rem; }
div[data-baseweb="tab-highlight"] { background-color: var(--mint-deep); }

/* Chat messages */
[data-testid="stChatMessage"] {
    background: var(--white);
    border-radius: 18px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 14px rgba(61,184,146,0.12);
    margin-bottom: 0.7rem;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 18px;
    border: 1.5px solid var(--mint);
    background: var(--white);
}

/* Sources */
.pages-line { font-size: 0.82rem; color: var(--muted); margin: 0.5rem 0 0.2rem 0; }
.pages-line b { color: var(--ink); }

[data-testid="stExpander"] {
    background: var(--mint-bg);
    border: none;
    border-radius: 12px;
}
</style>
""",
    unsafe_allow_html=True,
)

os.makedirs("data", exist_ok=True)

# ---------- Session state ----------
defaults = {
    "messages": [],
    "vector_store": None,
    "pdf_name": None,
    "pdf_path": None,
    "pages": 0,
    "chunks": 0,
    "pending_question": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

ROBOT_SVG = """
<svg width="110" height="120" viewBox="0 0 110 120" xmlns="http://www.w3.org/2000/svg">
<path d="M15 12 H95 Q103 12 103 20 V78 Q103 86 95 86 H68 L55 104 L42 86 H15 Q7 86 7 78 V20 Q7 12 15 12 Z" fill="#FFFFFF" stroke="#3DB892" stroke-width="5" stroke-linejoin="round"/>
<line x1="40" y1="30" x2="34" y2="18" stroke="#3DB892" stroke-width="4" stroke-linecap="round"/>
<line x1="70" y1="30" x2="76" y2="18" stroke="#3DB892" stroke-width="4" stroke-linecap="round"/>
<circle cx="33" cy="16" r="4" fill="#FFFFFF" stroke="#3DB892" stroke-width="3"/>
<circle cx="77" cy="16" r="4" fill="#FFFFFF" stroke="#3DB892" stroke-width="3"/>
<rect x="24" y="30" width="62" height="42" rx="20" fill="#FFFFFF" stroke="#3DB892" stroke-width="4"/>
<rect x="31" y="37" width="48" height="28" rx="14" fill="#7BD3B5"/>
<circle cx="45" cy="50" r="4" fill="#111827"/>
<circle cx="65" cy="50" r="4" fill="#111827"/>
<path d="M48 57 Q55 62 62 57" stroke="#111827" stroke-width="3" fill="none" stroke-linecap="round"/>
</svg>
"""

SUGGESTIONS = [
    "Summarize this document in 5 bullet points",
    "What are the key topics covered?",
    "Explain the main concepts in simple words",
]


def render_sources(sources):
    pages = sorted({s["page"] for s in sources})
    pages_text = ", ".join(str(p) for p in pages)
    st.markdown(
        f'<div class="pages-line">Referenced pages: <b>{pages_text}</b></div>',
        unsafe_allow_html=True,
    )
    with st.expander("View source passages"):
        for s in sources:
            st.caption(f"Page {s['page']}")
            st.write(s["text"])
            st.divider()


def show_pdf(path):
    """Show the uploaded PDF inside the app."""
    try:
        st.pdf(path, height=720)
    except Exception:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="720" style="border:none;border-radius:16px;"></iframe>',
            unsafe_allow_html=True,
        )


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<div class="brand">🤖 PDF Chatbot</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-sub">Clear answers, with the page to prove it.</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

    if uploaded_file and uploaded_file.name != st.session_state.pdf_name:
        pdf_path = os.path.join("data", uploaded_file.name)
        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Reading and indexing your PDF..."):
            vs, pages, chunks = build_index(pdf_path)

        st.session_state.vector_store = vs
        st.session_state.pdf_name = uploaded_file.name
        st.session_state.pdf_path = pdf_path
        st.session_state.pages = pages
        st.session_state.chunks = chunks
        st.session_state.messages = []
        st.toast("Your document is ready.", icon="✅")

    if st.session_state.pdf_name:
        st.markdown(
            f'<div class="doc-chip"><div class="name">📄 {st.session_state.pdf_name}</div>'
            f'<div class="meta">{st.session_state.pages} pages · '
            f'{st.session_state.chunks} sections</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------- Header ----------
st.markdown(
    '<div class="title-wrap">'
    '<span class="pill">AI PDF Chatbot</span>'
    "<h1>AI-Powered PDF Chatbot</h1>"
    "<p>Upload a PDF and ask questions from it</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ---------- Empty state (no PDF uploaded yet) ----------
if st.session_state.vector_store is None:
    robot_html = " ".join(line.strip() for line in ROBOT_SVG.strip().splitlines())
    st.markdown(
        f'<div class="empty-card">{robot_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### 💡 Try asking")
    demo_cols = st.columns(len(SUGGESTIONS))
    for i, (col, text) in enumerate(zip(demo_cols, SUGGESTIONS)):
        col.button(text, use_container_width=True, disabled=True, key=f"demo_{i}")

    st.chat_input("Ask your question", disabled=True)
    st.stop()

# ---------- Tabs: Chat / Document ----------
tab_chat, tab_doc = st.tabs(["💬 Chat", "📄 Document"])

with tab_doc:
    show_pdf(st.session_state.pdf_path)

with tab_chat:
    for msg in st.session_state.messages:
        avatar = "🧑" if msg["role"] == "user" else "🤖"
        with st.chat_message(msg["role"], avatar=avatar):
            st.write(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    if not st.session_state.messages:
        st.markdown("#### 💡 Try asking")
        cols = st.columns(len(SUGGESTIONS))
        for i, (col, text) in enumerate(zip(cols, SUGGESTIONS)):
            if col.button(text, use_container_width=True, key=f"sug_{i}"):
                st.session_state.pending_question = text
                st.rerun()

# ---------- Input ----------
question = st.chat_input("Ask your question")

if not question and st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    history = list(st.session_state.messages)

    with tab_chat:
        with st.chat_message("user", avatar="🧑"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Searching the document..."):
                stream, results = get_answer(
                    question, st.session_state.vector_store, history
                )
            answer = st.write_stream(stream)

            sources = [
                {
                    "page": r.metadata.get("page", 0) + 1,
                    "text": r.page_content[:300] + "...",
                }
                for r in results
            ]
            render_sources(sources)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )