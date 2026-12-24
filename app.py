"""Streamlit UI: chat with PDFs. Every answer comes with page citations."""
from __future__ import annotations

import logging
import uuid

import streamlit as st
from dotenv import load_dotenv

from rag.embeddings import Embedder
from rag.generate import Answer, OpenAICompatLLM
from rag.samples import build_sample_index
from rag.service import RagService

load_dotenv()
logger = logging.getLogger(__name__)
st.set_page_config(page_title="PDF RAG Assistant", page_icon=":books:", layout="wide")

SAMPLE_COLLECTION = "default"
MAX_QUESTIONS = 1000
EXAMPLES = [  # edit these to match your sample papers
    "How many parallel attention heads does the Transformer use?",
    "What is retrieval-augmented generation?",
    "How does LoRA reduce the number of trainable parameters?",
]


@st.cache_resource(show_spinner="Loading the embedding model (first time only)...")
def get_embedder() -> Embedder:
    return Embedder()


@st.cache_resource
def get_llm() -> OpenAICompatLLM:
    return OpenAICompatLLM()


@st.cache_resource(show_spinner="Preparing the sample papers (first visit can take a minute)...")
def get_sample_service() -> RagService:
    service = RagService(get_embedder(), get_llm(), collection=SAMPLE_COLLECTION)
    if not service.documents():  # fresh server without a baked-in index
        try:
            build_sample_index(service)
        except Exception:
            logger.exception("Could not build the sample index")
    return service


def get_upload_service() -> RagService:
    """Each visitor session gets its own private collection for uploaded PDFs."""
    if "upload_service" not in st.session_state:
        session_id = uuid.uuid4().hex[:8]
        st.session_state.upload_service = RagService(
            get_embedder(), get_llm(), db_path="chroma_uploads", collection=f"upload-{session_id}"
        )
    return st.session_state.upload_service


def render_answer(answer: Answer) -> None:
    st.markdown(answer.text)
    if not answer.grounded:
        st.warning("This answer has no verifiable citation. Treat it with caution.")
    if answer.citations:
        with st.expander(f"Sources ({len(answer.citations)})"):
            for c in answer.citations:
                st.markdown(f"**[{c.number}] {c.doc_name}, page {c.page_number}**")
                st.caption(c.snippet)


st.title("PDF RAG Assistant")
st.caption("Ask questions about PDFs. Every answer cites the pages it came from.")
try:
    get_llm()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

mode = st.sidebar.radio("Documents", ["Sample ML papers", "Upload my own PDF"])

if mode == "Sample ML papers":
    service = get_sample_service()
    history_key = "history_samples"
else:
    service = get_upload_service()
    history_key = "history_upload"
    uploaded = st.sidebar.file_uploader("PDF files (max 20 MB each)", type="pdf", accept_multiple_files=True)
    st.sidebar.caption("Uploads are processed on the server and sent to an LLM provider. Don't upload private documents.")
    done = st.session_state.setdefault("indexed_files", set())
    for f in uploaded or []:
        key = (f.name, f.size)
        if key in done:
            continue
        with st.spinner(f"Indexing {f.name} ..."):
            try:
                n_chunks = service.add_pdf_bytes(f.name, f.getvalue())
                st.sidebar.success(f"{f.name}: {n_chunks} chunks indexed")
            except ValueError as exc:
                st.sidebar.error(f"{f.name}: {exc}")
        done.add(key)

docs = service.documents()
if not docs:
    if mode == "Sample ML papers":
       st.error("The sample papers are not available right now. Try 'Upload my own PDF'.")
    else:
        st.info("Upload a PDF in the sidebar to get started.")
    st.stop()

st.sidebar.markdown("**Searching in**")
for name in docs:
    st.sidebar.write(f"- {name}")

if mode == "Sample ML papers":
    st.sidebar.markdown("**Try an example**")
    for example in EXAMPLES:
        if st.sidebar.button(example, key=example):
            st.session_state["queued"] = example
            st.rerun()

history = st.session_state.setdefault(history_key, [])
for item in history:
    with st.chat_message(item["role"]):
        if item["role"] == "user":
            st.markdown(item["content"])
        else:
            render_answer(item["answer"])

prompt = st.chat_input("Ask a question about the documents") or st.session_state.pop("queued", None)
if prompt and st.session_state.get("asked", 0) >= MAX_QUESTIONS:
    st.warning(f"This demo allows {MAX_QUESTIONS} questions per session to protect the free LLM quota. Reload to start a new session.")
    prompt = None
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching and thinking..."):
            try:
                answer = service.ask(prompt)
            except ValueError as exc:
                st.warning(str(exc))
                st.stop()
            except Exception:
                logger.exception("Question failed")
                st.error("The language model call failed. This is often a rate limit: wait a minute and try again.")
                st.stop()
        render_answer(answer)
    history.append({"role": "user", "content": prompt})
    history.append({"role": "assistant", "answer": answer})
    st.session_state["asked"] = st.session_state.get("asked", 0) + 1