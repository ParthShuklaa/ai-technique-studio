"""Page 3 – Fine-tuning: teach the label set from examples, and see what it doesn't learn."""
import os

import pandas as pd
import streamlit as st

from core import config, lab, techniques as T
from core.evaluate import run_eval, summarise
from core.finetune import FastTuner, LoraTuner, learning_curve
from core.ui import sidebar

st.set_page_config(page_title="3 Fine-tuning", page_icon="🎯", layout="wide")
uc = sidebar()
st.title("🎯 3 · Fine-tuning")

lab.lab_box(
    "Fine-tuning",
    "Teach a model your exact labels from examples, and find out what it can't learn.",
    ["Look at the **training data**: questions with the correct label, and no documents.",
     "Choose the number of examples and click **Fine-tune**.",
     "Click **Plot the learning curve**: how many examples are enough?",
     "Score the fine-tuned model. Compare **label correct %** and **fact correct %** with RAG.",
     "Optional, if your machine has the extra packages: run a **real LoRA** fine-tune of a small language model."],
    ["ft_trained", "ft_curve"])

st.markdown("### Training data")
st.dataframe(pd.DataFrame(uc.train).head(8), hide_index=True, width="stretch")
counts = pd.Series([r["label"] for r in uc.train]).value_counts().rename("examples")
st.caption("Examples per label: " + ", ".join(f"{k} {v}" for k, v in counts.items()))

mode = st.radio("Fine-tuning mode", ["Fast (1 second, CPU)", "Real LoRA on a small language model (minutes)"],
                horizontal=True)

if mode.startswith("Fast"):
    st.caption("A small text classifier learns your labels from the examples. Same data and same evaluation "
               "as a full fine-tune, so you see the effect instantly.")
    n = st.slider("Training examples to use", 8, len(uc.train), len(uc.train), 4, help="# CHANGE: try 8, 20, 50")
    if st.button("🎯 Fine-tune", type="primary"):
        st.session_state["tuner"] = FastTuner(uc.labels).train(uc.train, n_examples=n)
        st.session_state["tuner_is_default"] = False
        df = run_eval(T.finetuned, uc, tuner=st.session_state["tuner"])
        st.session_state["results"]["Fine-tuned"] = summarise(df, "Fine-tuned")
        st.session_state["ft_df"] = df
        lab.tick("ft_trained")
else:
    st.warning("Needs: `pip install -r requirements-finetune.txt`. The first run downloads the base model "
               "(about 270 MB). On a laptop CPU allow 5–10 minutes.")
    c1, c2, c3 = st.columns(3)
    base = c1.text_input("Base model", "HuggingFaceTB/SmolLM2-135M-Instruct", help="# CHANGE: any small instruct model")
    steps = c2.number_input("Training steps", 20, 400, 80, 20, help="# CHANGE: more steps = better fit, longer run")
    rank = c3.number_input("LoRA rank r", 2, 32, 8, 2)
    if st.button("🚀 Run real LoRA fine-tune", type="primary"):
        try:
            tuner = LoraTuner(uc.labels, base_model=base)
            bar, chart = st.progress(0.0, text="Starting…"), st.empty()
            losses = []

            def on_step(step, total, loss):
                losses.append(loss)
                bar.progress(step / total, text=f"step {step}/{total} · loss {loss:.3f}")
                if step % 5 == 0:
                    chart.line_chart(pd.DataFrame({"loss": losses}))

            tuner.train(uc.train, steps=int(steps), rank=int(rank), on_step=on_step)
            st.success(f"Trained {tuner.trainable:,} parameters ({tuner.trainable_share:.2%} of the model).")
            os.makedirs(config.ADAPTER_DIR, exist_ok=True)
            tuner.save(str(config.ADAPTER_DIR / f"{uc.key}-lora"))
            st.session_state["tuner"] = tuner
            st.session_state["tuner_is_default"] = False
            with st.spinner("Scoring on the evaluation set…"):
                df = run_eval(T.finetuned, uc, tuner=tuner)
            st.session_state["results"]["Fine-tuned (LoRA)"] = summarise(df, "Fine-tuned (LoRA)")
            st.session_state["ft_df"] = df
            lab.tick("ft_trained")
        except ImportError:
            st.error("The LoRA packages aren't installed. Run: pip install -r requirements-finetune.txt")
        except Exception as e:
            st.error(f"LoRA run failed: {e}")

if "ft_df" in st.session_state:
    shown = {k: v for k, v in st.session_state["results"].items()}
    st.dataframe(pd.DataFrame(shown.values()), hide_index=True, width="stretch")
    df = st.session_state["ft_df"]
    st.info("**Read the table:** the fine-tuned model gets the labels right far more often, with a much shorter "
            "prompt. Its **fact correct %** is still zero: it learnt the labels, not your documents.")
    with st.expander("Questions it labelled wrongly (look at the wording)"):
        st.dataframe(df[~df.label_correct][["question", "expected_label", "label"]], hide_index=True,
                     width="stretch")
        st.caption("Most misses use phrasing that never appears in the training data. "
                   "Fix: add examples written the way real users write.")

st.markdown("### Learning curve")
if st.button("📈 Plot the learning curve"):
    st.session_state["curve"] = learning_curve(uc.labels, uc.train, uc.eval)
    lab.tick("ft_curve")
if "curve" in st.session_state:
    curve = pd.DataFrame(st.session_state["curve"]).set_index("training_examples")
    st.line_chart(curve)
    st.caption("Accuracy rises fast with the first examples, then flattens. After that, *different* examples "
               "help more than *more of the same*.")

st.divider()
lab.notes("Fine-tuning", "What did fine-tuning fix that prompting and RAG didn't? What did it not fix?")
