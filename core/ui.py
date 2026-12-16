"""Shared sidebar and cached objects, so every page works on the same use case."""
import streamlit as st

from core import config, lab
from core.finetune import FastTuner
from core.rag import Embedder, RagIndex
from core.usecases import list_usecases, load_usecase


@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_embedder_kind():
    return Embedder(prefer_model=True)


def sidebar():
    lab.init()
    keys = list_usecases()
    titles = {k: load_usecase(k).title for k in keys}
    st.session_state.setdefault("usecase", keys[0])
    with st.sidebar:
        st.markdown("### AI Technique Studio")
        choice = st.selectbox("Use case", keys, index=keys.index(st.session_state["usecase"]),
                              format_func=lambda k: titles[k])
        if choice != st.session_state["usecase"]:
            st.session_state["usecase"] = choice
            for k in ["index", "index_key", "tuner", "tuner_is_default", "docs_override", "results",
                      "compare", "rag_df", "ft_df", "curve", "decision", "edited_prompt"]:
                st.session_state.pop(k, None)
            lab.init()
        st.session_state["participant"] = st.text_input("Your name (for the lab report)",
                                                        value=st.session_state.get("participant", ""))
        st.caption(f"Model mode: **{config.LLM_MODE}**" + ("  (no keys needed)" if config.LLM_MODE == "mock" else ""))
        done = len(st.session_state["done"])
        st.progress(done / len(lab.CHECKPOINTS), text=f"Lab progress: {done}/{len(lab.CHECKPOINTS)} checkpoints")
    uc = load_usecase(st.session_state["usecase"])
    if "docs_override" in st.session_state:
        uc.docs = st.session_state["docs_override"]
    return uc


def get_index(uc, chunk_words=40):
    key = (uc.key, chunk_words, hash(tuple(sorted(uc.docs.items()))))
    if st.session_state.get("index_key") != key:
        st.session_state["index"] = RagIndex(uc.docs, chunk_words=chunk_words, embedder=get_embedder_kind())
        st.session_state["index_key"] = key
    return st.session_state["index"]


def get_tuner(uc):
    """The fine-tuned model from the Fine-tuning page, or a default fast one if none was trained yet."""
    if "tuner" not in st.session_state:
        st.session_state["tuner"] = FastTuner(uc.labels).train(uc.train)
        st.session_state["tuner_is_default"] = True
    return st.session_state["tuner"]
