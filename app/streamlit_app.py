"""Chat UI.  Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "src"))

import tempfile
from pathlib import Path

import streamlit as st

from rag.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Assistant", page_icon="📚", layout="wide")


@st.cache_resource
def get_rag() -> RAGPipeline:
    return RAGPipeline()


rag = get_rag()

with st.sidebar:
    st.header("📂 Knowledge base")
    st.metric("Chunks indexed", rag.store.count())
    files = st.file_uploader("Upload documents", type=["pdf", "md", "txt", "html"], accept_multiple_files=True)
    if files and st.button("Ingest", type="primary"):
        with st.spinner("Chunking & embedding..."), tempfile.TemporaryDirectory() as tmp:
            n = 0
            for f in files:
                p = Path(tmp) / f.name
                p.write_bytes(f.getvalue())
                n += rag.ingest(p)
        st.success(f"Added {n} chunks")
        st.rerun()
    if st.button("Load sample docs"):
        rag.ingest("data/sample")
        st.rerun()
    st.divider()
    rewrite = st.toggle("Query rewriting (multi-query)", value=rag.cfg.use_query_rewrite)
    show_debug = st.toggle("Show retrieval debug", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []

st.title("📚 RAG Assistant")

st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])

if question := st.chat_input("Ask about your documents..."):
    st.chat_message("user").markdown(question)
    history = st.session_state.messages[-6:]
    with st.chat_message("assistant"):
        with st.spinner("Retrieving..."):
            r = rag.retrieve(question, history, rewrite=rewrite)
        answer = st.write_stream(rag.stream_answer(question, r, history))
        with st.expander(f"📎 Sources ({len(r.chunks)})"):
            for i, sc in enumerate(r.chunks, 1):
                m = sc.chunk.metadata
                st.markdown(f"**[{i}] {m.get('source')}**" + (f" — p.{m['page']}" if m.get("page") else "") + f"  · score `{sc.score:.3f}`")
                st.caption(sc.chunk.text[:500] + ("…" if len(sc.chunk.text) > 500 else ""))
        if show_debug:
            with st.expander("🔍 Retrieval debug"):
                st.json({"queries": r.queries, "timings_ms": r.timings})
    st.session_state.messages += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
