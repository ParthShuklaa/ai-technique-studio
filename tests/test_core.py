"""Run with:  pytest -q   (or the 'Run the tests' launch config in VS Code)

These tests pin the lab's key lessons, so a change that breaks the story fails loudly.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import techniques as T                     # noqa: E402
from core.evaluate import run_eval, summarise        # noqa: E402
from core.finetune import FastTuner                  # noqa: E402
from core.rag import Embedder, RagIndex              # noqa: E402
from core.usecases import list_usecases, load_usecase  # noqa: E402

USECASES = list_usecases()


@pytest.fixture(scope="module", params=USECASES)
def setup(request):
    uc = load_usecase(request.param)
    index = RagIndex(uc.docs, embedder=Embedder(prefer_model=False))   # TF-IDF keeps tests offline and fast
    tuner = FastTuner(uc.labels).train(uc.train)
    return uc, index, tuner


def test_four_usecases_load():
    assert len(USECASES) == 4
    for key in USECASES:
        uc = load_usecase(key)
        assert uc.docs and uc.train and uc.eval
        assert {r["label"] for r in uc.train} == set(uc.labels)


def test_zero_shot_does_not_use_our_labels(setup):
    uc, _, _ = setup
    s = summarise(run_eval(T.zero_shot, uc), "zero")
    assert s["valid label %"] == 0


def test_listing_labels_in_the_prompt_fixes_the_format(setup):
    uc, _, _ = setup
    edited = T.zero_shot_system(uc) + "\nAllowed labels: " + ", ".join(uc.labels)
    s = summarise(run_eval(T.zero_shot, uc, system=edited), "edited")
    assert s["valid label %"] == 100


def test_prompting_alone_cannot_get_facts(setup):
    uc, _, _ = setup
    assert summarise(run_eval(T.few_shot, uc), "few")["fact correct %"] == 0


def test_rag_gets_the_facts(setup):
    uc, index, _ = setup
    df = run_eval(T.rag, uc, index=index)
    assert df.source_found.mean() >= 0.8
    assert df.fact_correct.mean() >= 0.8


def test_finetuning_beats_few_shot_on_labels(setup):
    uc, _, tuner = setup
    few = summarise(run_eval(T.few_shot, uc), "few")["label correct %"]
    ft = summarise(run_eval(T.finetuned, uc, tuner=tuner), "ft")["label correct %"]
    assert ft > few


def test_rag_plus_finetuned_wins_on_both(setup):
    uc, index, tuner = setup
    s = summarise(run_eval(T.rag_plus_finetuned, uc, index=index, tuner=tuner), "both")
    assert s["label correct %"] >= 70 and s["fact correct %"] >= 80


def test_changing_a_document_changes_the_answer():
    uc = load_usecase("invoice_compliance")
    docs = dict(uc.docs)
    docs["payment_terms.md"] = docs["payment_terms.md"].replace("45 days", "30 days")
    index = RagIndex(docs, embedder=Embedder(prefer_model=False))
    r = T.rag(uc, "INV-1234 is correct on rate and timing. What are the payment terms?", index)
    assert "30 days" in r["answer"] and "45 days" not in r["answer"]
