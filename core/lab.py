"""Guided-lab helpers: checkpoints, notes and the downloadable lab report."""
import datetime

import streamlit as st

CHECKPOINTS = {
    "home": "Picked a use case and read the problem",
    "zero_shot_run": "Ran zero-shot on the evaluation set",
    "few_shot_run": "Ran few-shot on the evaluation set",
    "prompt_edited": "Edited the zero-shot prompt and re-ran it",
    "rag_run": "Ran RAG on the evaluation set",
    "doc_changed": "Changed a document and saw the answer change",
    "ft_trained": "Fine-tuned a model",
    "ft_curve": "Plotted accuracy against training-set size",
    "compare_run": "Compared all techniques side by side",
    "decision_made": "Chose a technique with the decision guide",
}


def init():
    st.session_state.setdefault("done", set())
    st.session_state.setdefault("notes", {})
    st.session_state.setdefault("results", {})


def tick(key):
    init()
    st.session_state["done"].add(key)


def lab_box(title, goal, steps, checks):
    """The guided-lab panel shown at the top of each page."""
    init()
    with st.expander(f"🧪 Lab: {title}", expanded=True):
        st.markdown(f"**Goal:** {goal}")
        for i, s in enumerate(steps, 1):
            st.markdown(f"{i}. {s}")
        st.markdown("**Checkpoints**")
        for key in checks:
            st.markdown(("✅ " if key in st.session_state["done"] else "⬜ ") + CHECKPOINTS[key])


def notes(page_key, question):
    init()
    st.markdown(f"**📝 Your observation:** {question}")
    st.session_state["notes"][page_key] = st.text_area(
        "Write 1–3 lines. It goes into your lab report.", value=st.session_state["notes"].get(page_key, ""),
        key=f"note_{page_key}", label_visibility="collapsed")


def report_markdown(name, usecase_title):
    init()
    lines = [f"# Lab report – AI Technique Studio", "",
             f"- Participant: {name or '(not entered)'}", f"- Use case: {usecase_title}",
             f"- Date: {datetime.date.today():%d %b %Y}", "", "## Checkpoints"]
    for key, text in CHECKPOINTS.items():
        lines.append(f"- [{'x' if key in st.session_state['done'] else ' '}] {text}")
    lines += ["", "## Results"]
    for name_, summary in st.session_state["results"].items():
        lines.append(f"- **{name_}**: " + ", ".join(f"{k} {v}" for k, v in summary.items() if k != "technique"))
    lines += ["", "## Observations"]
    for page, note in st.session_state["notes"].items():
        lines.append(f"- **{page}**: {note or '(blank)'}")
    return "\n".join(lines) + "\n"
