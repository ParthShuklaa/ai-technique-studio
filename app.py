"""AI Technique Studio – Home.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from core import lab
from core.ui import sidebar

st.set_page_config(page_title="AI Technique Studio", page_icon="🧪", layout="wide")
uc = sidebar()

st.title("🧪 AI Technique Studio")
st.subheader("Prompting vs RAG vs fine-tuning, on a real industry problem")

lab.lab_box(
    "Start here",
    "Understand the business problem before choosing any AI technique.",
    ["Pick a **use case** in the sidebar and type your name.",
     "Read the problem, the label set and the documents below.",
     "Work through the pages in order: **1 Prompting → 2 RAG → 3 Fine-tuning → 4 Compare → 5 Decide and report**.",
     "On each page: do the lab steps, watch the checkpoints turn green, and write one observation.",
     "On page 5, download your lab report and submit it."],
    ["home"])

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"### {uc.title}")
    st.markdown(f"**Industry:** {uc.industry}")
    st.info(uc.problem)
    st.markdown("**Every answer must do two things:**")
    st.markdown(f"1. Pick exactly one label from: `{'`, `'.join(uc.labels)}`\n"
                "2. Give the key fact, taken from the company's own documents")
with c2:
    st.markdown("**Data in this use case**")
    st.dataframe(pd.DataFrame([
        {"what": "Documents (for RAG)", "count": len(uc.docs)},
        {"what": "Training examples (for fine-tuning)", "count": len(uc.train)},
        {"what": "Evaluation questions (for scoring)", "count": len(uc.eval)},
    ]), hide_index=True, width="stretch")

st.markdown("### The three techniques")
st.markdown("""
| Technique | What changes | Good at | Weak at |
|---|---|---|---|
| **Prompting** | Only the instructions you send | Fast to try, free to change | Facts it was never told; consistent labels |
| **RAG** | You send the relevant document text with the question | Facts from your documents, with a source | Strict labels; depends on retrieval |
| **Fine-tuning** | The model's weights learn from examples | Exact labels and format, short prompts | Facts that change; needs training data |
""")

with st.expander("📄 Read the documents"):
    for name, text in uc.docs.items():
        st.markdown(f"**{name}**")
        st.code(text.strip(), language="markdown")
with st.expander("🔍 See 5 evaluation questions"):
    st.dataframe(pd.DataFrame(uc.eval[:5]), hide_index=True, width="stretch")

if st.button("✅ I've read the problem – mark this checkpoint", type="primary"):
    lab.tick("home"); st.rerun()
