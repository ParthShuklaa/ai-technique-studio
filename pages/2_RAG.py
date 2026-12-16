"""Page 2 – RAG: chunk, embed, retrieve, answer from the documents, and update a document live."""
import pandas as pd
import streamlit as st

from core import lab, techniques as T
from core.evaluate import run_eval, summarise
from core.ui import get_index, sidebar

st.set_page_config(page_title="2 RAG", page_icon="📚", layout="wide")
uc = sidebar()
st.title("📚 2 · RAG (retrieval-augmented generation)")

lab.lab_box(
    "RAG",
    "Give the model the company's facts at question time, and see what that fixes.",
    ["Look at **Step 1** to see how the documents are cut into chunks. Try a different chunk size.",
     "In **Step 2**, ask a question and read the retrieved chunks and their scores.",
     "Click **Score RAG** and compare its **fact correct %** with the prompting results.",
     "In **Step 4**, change a fact in one document (for example a rate or a number of days), save it, and ask again."],
    ["rag_run", "doc_changed"])

st.markdown("### Settings")
c1, c2, c3 = st.columns(3)
chunk_words = c1.slider("Chunk size (words)", 10, 80, 40, 5, help="# CHANGE: smaller = more precise, bigger = more context")
top_k = c2.slider("Top-K chunks sent to the model", 1, 5, 2, help="# CHANGE: more chunks = more tokens and more noise")
min_score = c3.slider("Minimum similarity", 0.0, 0.5, 0.05, 0.01, help="# CHANGE: below this, a chunk isn't sent")
index = get_index(uc, chunk_words)
st.caption(f"Embeddings: **{index.embedder.kind}** · {len(index.chunks)} chunks from {len(uc.docs)} documents")

st.markdown("### Step 1 · Chunks")
st.dataframe(pd.DataFrame(index.chunks)[["id", "text"]], hide_index=True, width="stretch", height=200)

st.markdown("### Step 2 · Retrieve and answer")
q = st.selectbox("Question", [r["question"] for r in uc.eval], key="rag_q")
custom = st.text_input("…or type your own question", key="rag_custom")
question = custom or q
r = T.rag(uc, question, index, k=top_k, min_score=min_score)
hits = index.retrieve(question, k=top_k, min_score=min_score)
c1, c2 = st.columns([2, 3])
with c1:
    st.markdown("**Retrieved chunks**")
    if hits:
        st.dataframe(pd.DataFrame(hits)[["score", "source", "text"]], hide_index=True, width="stretch")
    else:
        st.warning("Nothing above the minimum similarity, so the model is told: not found.")
with c2:
    st.markdown("**Grounded answer**")
    st.success(r["answer"])
    st.markdown(f"**Label:** `{r['label']}` · **Sources:** {', '.join(r['sources']) or 'none'}")
    st.caption(f"~{r['tokens_in']} tokens in (the context costs tokens)")
    with st.expander("See the full prompt with context"):
        st.code(r["prompt"], language="text")

st.markdown("### Step 3 · Score RAG on the evaluation set")
if st.button("Score RAG", type="primary"):
    df = run_eval(T.rag, uc, index=index, k=top_k, min_score=min_score)
    st.session_state["results"]["RAG"] = summarise(df, "RAG")
    st.session_state["rag_df"] = df
    lab.tick("rag_run")
if "rag_df" in st.session_state:
    df = st.session_state["rag_df"]
    shown = {k: v for k, v in st.session_state["results"].items() if k.startswith(("Prompt", "RAG"))}
    st.dataframe(pd.DataFrame(shown.values()), hide_index=True, width="stretch")
    st.markdown(f"Right document retrieved for **{df.source_found.mean():.0%}** of questions. "
                "If retrieval misses, no model can answer correctly.")
    with st.expander("Questions where retrieval missed"):
        st.dataframe(df[~df.source_found][["question", "answer"]], hide_index=True, width="stretch")

st.markdown("### Step 4 · The business changes a fact")
doc = st.selectbox("Document to edit", list(uc.docs))
new_text = st.text_area("Edit the text, then save", value=uc.docs[doc], height=120, key=f"edit_{doc}")
c1, c2 = st.columns(2)
if c1.button("💾 Save and re-index"):
    docs = dict(uc.docs); docs[doc] = new_text
    st.session_state["docs_override"] = docs
    lab.tick("doc_changed")
    st.toast("Re-indexed. No training needed: ask the question again in Step 2.")
    st.rerun()
if c2.button("↩️ Restore original documents"):
    st.session_state.pop("docs_override", None); st.rerun()
st.info("**This is the main reason to choose RAG:** when a fact changes, you update a document, not the model.")

st.divider()
lab.notes("RAG", "Which score went up compared with prompting, which didn't, and why?")
