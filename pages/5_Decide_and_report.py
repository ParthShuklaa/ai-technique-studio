"""Page 5 – Decide: a short decision guide, then download the lab report."""
import pandas as pd
import streamlit as st

from core import lab
from core.ui import sidebar

st.set_page_config(page_title="5 Decide and report", page_icon="🧭", layout="wide")
uc = sidebar()
st.title("🧭 5 · Decide and report")

lab.lab_box(
    "Decide",
    "Turn what you measured into a decision you can explain to a client.",
    ["Answer the four questions about **your** use case.",
     "Read the recommendation, and check it against your comparison on page 4.",
     "Download your lab report and submit it."],
    ["decision_made"])

st.markdown("### Four questions")
facts_change = st.radio("1. Do the facts the answers depend on change often (rates, policies, KB articles)?",
                        ["Yes, monthly or more", "Rarely"], horizontal=True)
strict_format = st.radio("2. Must every answer use an exact label, code or format?", ["Yes", "No"], horizontal=True)
has_examples = st.radio("3. Do you have a few hundred correct, labelled examples?", ["Yes", "No"], horizontal=True)
needs_source = st.radio("4. Must the answer show where it came from (audit, compliance)?", ["Yes", "No"], horizontal=True)

use_rag = facts_change.startswith("Yes") or needs_source == "Yes"
use_ft = strict_format == "Yes" and has_examples == "Yes"
if use_rag and use_ft:
    rec, why = "RAG + fine-tuning", "RAG keeps facts current and cited; fine-tuning makes the labels exact."
elif use_rag:
    rec, why = "RAG (with a good prompt)", "Facts live in documents that change or must be cited."
elif use_ft:
    rec, why = "Fine-tuning", "Stable knowledge, a strict format, and enough examples to learn it."
else:
    rec, why = "Prompting (start here)", "Nothing here needs more. Measure, and add RAG or fine-tuning only when the numbers say so."
if strict_format == "Yes" and has_examples == "No":
    why += " You need an exact format but have no examples yet: start with few-shot prompting and collect examples."

if st.button("🧭 Show my recommendation", type="primary"):
    st.session_state["decision"] = (rec, why)
    lab.tick("decision_made")
if "decision" in st.session_state:
    rec, why = st.session_state["decision"]
    st.success(f"**Recommendation: {rec}**\n\n{why}")

st.markdown("### Rules of thumb")
st.markdown("""
1. **Start with prompting.** It's free to change, and it sets the baseline.
2. **Add RAG for facts.** Anything that changes or must be cited belongs in documents, not in weights.
3. **Fine-tune for behaviour.** Labels, format and tone, once you have good examples.
4. **Combine them** when you need both, as most production systems do.
5. **Always measure** on a fixed evaluation set before and after every change.
""")

st.divider()
lab.notes("Decision", "Your recommendation for this use case, in one or two lines a client would understand.")

st.markdown("### Your lab report")
if st.session_state["results"]:
    st.dataframe(pd.DataFrame(st.session_state["results"].values()), hide_index=True, width="stretch")
report = lab.report_markdown(st.session_state.get("participant", ""), uc.title)
st.download_button("⬇️ Download lab report (.md)", report,
                   file_name=f"lab_report_{uc.key}.md", mime="text/markdown", type="primary")
with st.expander("Preview the report"):
    st.markdown(report)
