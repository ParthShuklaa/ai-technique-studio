"""Page 4 – Compare: every technique on the same questions, plus the combination."""
import pandas as pd
import streamlit as st

from core import lab, techniques as T
from core.evaluate import run_eval, summarise
from core.ui import get_index, get_tuner, sidebar

st.set_page_config(page_title="4 Compare", page_icon="📊", layout="wide")
uc = sidebar()
st.title("📊 4 · Compare all techniques")

lab.lab_box(
    "Compare",
    "Put every technique on the same evaluation set and read the trade-offs.",
    ["Click **Run the comparison**.",
     "Find the best technique for **labels**, the best for **facts**, and the cheapest.",
     "Look at **RAG + fine-tuned**. Why does it win on both?",
     "Open the per-question view and find one question where every technique failed."],
    ["compare_run"])

if st.session_state.get("tuner_is_default", True):
    st.caption("No fine-tuned model from page 3 yet, so a default fast fine-tune on all training data is used.")

if st.button("▶️ Run the comparison", type="primary"):
    index, tuner = get_index(uc), get_tuner(uc)
    runs = {
        "Prompt: zero-shot": run_eval(T.zero_shot, uc),
        "Prompt: few-shot": run_eval(T.few_shot, uc),
        "RAG": run_eval(T.rag, uc, index=index),
        "Fine-tuned": run_eval(T.finetuned, uc, tuner=tuner),
        "RAG + fine-tuned": run_eval(T.rag_plus_finetuned, uc, index=index, tuner=tuner),
    }
    st.session_state["compare"] = runs
    for name, df in runs.items():
        st.session_state["results"][name] = summarise(df, name)
    lab.tick("compare_run")

if "compare" in st.session_state:
    runs = st.session_state["compare"]
    table = pd.DataFrame([summarise(df, n) for n, df in runs.items()])
    st.dataframe(table, hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Quality (%)**")
        st.bar_chart(table.set_index("technique")[["label correct %", "fact correct %"]], stack=False)
    with c2:
        st.markdown("**Cost (₹ per 1,000 questions)**")
        st.bar_chart(table.set_index("technique")[["cost ₹ per 1,000"]])

    st.markdown("""
**How to read it**
- **Prompting** is the cheapest to build, but it can't know your facts, and labels drift.
- **RAG** is the only single technique that gets the **facts** right, because it reads your documents.
- **Fine-tuning** gets the **labels** right most often, with the shortest prompt, but knows no facts.
- **RAG + fine-tuned** combines them: the fine-tuned model picks the label, RAG supplies the facts.
""")
    st.markdown("### Per-question view")
    q = st.selectbox("Question", [r["question"] for r in uc.eval], key="cmp_q")
    rows = []
    for name, df in runs.items():
        r = df[df.question == q].iloc[0]
        rows.append({"technique": name, "label": r.label, "label ✓": "✅" if r.label_correct else "❌",
                     "fact ✓": "✅" if r.fact_correct else "❌", "answer": r.answer})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.divider()
lab.notes("Compare", "Which technique would you ship for this use case, and what would it cost per 1,000 questions?")
