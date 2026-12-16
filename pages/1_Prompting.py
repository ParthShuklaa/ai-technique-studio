"""Page 1 – Prompting: zero-shot vs few-shot, and what an edited prompt can and can't fix."""
import pandas as pd
import streamlit as st

from core import lab, techniques as T
from core.evaluate import run_eval, summarise
from core.llm import estimate_tokens
from core.ui import sidebar

st.set_page_config(page_title="1 Prompting", page_icon="✍️", layout="wide")
uc = sidebar()
st.title("✍️ 1 · Prompting")

lab.lab_box(
    "Prompting",
    "See how far instructions alone can go, and where they stop.",
    ["Pick a question and click **Run on one question**. Compare the zero-shot and few-shot answers.",
     "Click **Score zero-shot** and **Score few-shot** on the whole evaluation set.",
     "In the zero-shot prompt editor, add the line `Allowed labels:` followed by every label, then click **Score my edited prompt**.",
     "Look at the **fact correct %** column for every run. Can any prompt make it rise? Why not?"],
    ["zero_shot_run", "few_shot_run", "prompt_edited"])

q = st.selectbox("Question", [r["question"] for r in uc.eval])
row = next(r for r in uc.eval if r["question"] == q)
st.caption(f"Expected label: `{row['label']}` · key fact: **{row['fact']}** (from {row['source']})")

if st.button("Run on one question"):
    c1, c2 = st.columns(2)
    for col, fn in [(c1, T.zero_shot), (c2, T.few_shot)]:
        r = fn(uc, q)
        with col:
            st.markdown(f"#### {r['technique']}")
            ok = "✅" if r["label"] == row["label"] else "❌"
            st.markdown(f"**Label:** `{r['label']}` {ok}")
            st.markdown(f"**Answer:** {r['answer']}")
            st.caption(f"~{r['tokens_in']} tokens in, ~{r['tokens_out']} out")
            with st.expander("See the full prompt"):
                st.code(r["prompt"], language="text")

st.divider()
st.markdown("### Score on the evaluation set")
c1, c2 = st.columns(2)
if c1.button("Score zero-shot", width="stretch"):
    st.session_state["results"]["Prompt: zero-shot"] = summarise(run_eval(T.zero_shot, uc), "Prompt: zero-shot")
    lab.tick("zero_shot_run")
if c2.button("Score few-shot", width="stretch"):
    st.session_state["results"]["Prompt: few-shot"] = summarise(run_eval(T.few_shot, uc), "Prompt: few-shot")
    lab.tick("few_shot_run")

st.markdown("#### Edit the zero-shot prompt")
st.caption("# CHANGE: this is the instruction sent with every question. Try adding the allowed labels.")
edited = st.text_area("Zero-shot system prompt", value=st.session_state.get("edited_prompt", T.zero_shot_system(uc)), height=110)
st.session_state["edited_prompt"] = edited
st.caption(f"~{estimate_tokens(edited)} tokens per call for this instruction")
if st.button("Score my edited prompt"):
    st.session_state["results"]["Prompt: my edit"] = summarise(
        run_eval(T.zero_shot, uc, system=edited), "Prompt: my edit")
    lab.tick("prompt_edited")

shown = {k: v for k, v in st.session_state["results"].items() if k.startswith("Prompt")}
if shown:
    st.dataframe(pd.DataFrame(shown.values()), hide_index=True, width="stretch")
    st.info("**Read the table:** listing the labels fixes the *format*. No prompt fixes the *facts*: "
            "the model has never seen this company's contract or policy. That's what RAG is for.")

st.divider()
lab.notes("Prompting", "What did adding the label list change, and what did it not change?")
