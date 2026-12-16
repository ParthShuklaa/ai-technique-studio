"""The three techniques (and one combination), each returning the same result shape.

result = {"technique", "label", "answer", "sources", "prompt", "tokens_in", "tokens_out", "seconds"}

In mock mode the answers are produced by simple, predictable rules so the lab runs
anywhere without keys. In azure / local mode the same prompts go to a real model.
"""
import json
import re
import time

from core import llm

JSON_SHAPE = '{"label": "...", "answer": "..."}'


# ---------------------------------------------------------------- prompts
def zero_shot_system(uc):
    return (f"You are an assistant for {uc.industry.lower()}. Answer the user's question in one line. "
            f"Reply as JSON: {JSON_SHAPE}")


def few_shot_system(uc, n_examples=3):
    seen, examples = set(), []
    for row in uc.train:
        if row["label"] not in seen and len(examples) < n_examples:
            seen.add(row["label"]); examples.append(row)
    shots = "\n".join(f'Q: {r["question"]}\nA: {json.dumps({"label": r["label"], "answer": "..."})}' for r in examples)
    return (f"You are an assistant for {uc.industry.lower()}. Classify the request and answer it in one line.\n"
            f"Allowed labels: {', '.join(uc.labels)}\nReply as JSON: {JSON_SHAPE}\n\nExamples:\n{shots}")


def rag_system(uc, chunks):
    context = "\n".join(f"[{c['source']}] {c['text']}" for c in chunks) or "(nothing relevant found)"
    return (few_shot_system(uc) + "\n\nAnswer ONLY from the context below and name the source file. "
            "If the context does not contain the answer, say 'Not found in the documents.'\n\n"
            f"CONTEXT:\n{context}")


# ---------------------------------------------------------------- helpers
def _parse(text):
    try:
        data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        return str(data.get("label", "")), str(data.get("answer", ""))
    except Exception:
        return "", text.strip()


def _cue_label(question, cues, default):
    q = question.lower()
    for cue, label in cues.items():
        if cue in q:
            return label
    return default


def _result(technique, label, answer, sources, system, question, t_out_text, seconds, t_in=None, t_out=None):
    prompt = system + "\n\nUSER: " + question
    return {"technique": technique, "label": label, "answer": answer, "sources": sources, "prompt": prompt,
            "tokens_in": t_in or llm.estimate_tokens(prompt), "tokens_out": t_out or llm.estimate_tokens(t_out_text),
            "seconds": round(seconds, 3)}


def _live(system, question):
    text, t_in, t_out, secs = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": question}])
    label, answer = _parse(text)
    return label, answer, t_in, t_out, secs, text


# ---------------------------------------------------------------- techniques
def zero_shot(uc, question, system=None):
    system = system or zero_shot_system(uc)
    t0 = time.time()
    if llm.is_live():
        label, answer, t_in, t_out, secs, raw = _live(system, question)
        return _result("Prompt: zero-shot", label, answer, [], system, question, raw, secs, t_in, t_out)
    # Mock: without the label list the model invents its own labels.
    # If the prompt you wrote lists every allowed label, it starts using them.
    if all(l in system for l in uc.labels):
        label = _cue_label(question, uc.few_shot_cues, uc.default_label)
    else:
        label = _cue_label(question, uc.zero_shot_cues, "Needs review")
    answer = uc.generic_answer
    return _result("Prompt: zero-shot", label, answer, [], system, question,
                   json.dumps({"label": label, "answer": answer}), time.time() - t0)


def few_shot(uc, question, system=None):
    system = system or few_shot_system(uc)
    t0 = time.time()
    if llm.is_live():
        label, answer, t_in, t_out, secs, raw = _live(system, question)
        return _result("Prompt: few-shot", label, answer, [], system, question, raw, secs, t_in, t_out)
    label = _cue_label(question, uc.few_shot_cues, uc.default_label)
    answer = uc.generic_answer
    return _result("Prompt: few-shot", label, answer, [], system, question,
                   json.dumps({"label": label, "answer": answer}), time.time() - t0)


def rag(uc, question, index, k=2, min_score=0.05):
    t0 = time.time()
    chunks = index.retrieve(question, k=k, min_score=min_score)
    sources = [c["source"] for c in chunks]
    system = rag_system(uc, chunks)
    if llm.is_live():
        label, answer, t_in, t_out, secs, raw = _live(system, question)
        return _result("RAG", label, answer, sources, system, question, raw, secs, t_in, t_out)
    label = _cue_label(question, uc.few_shot_cues, uc.default_label)
    answer = f"{chunks[0]['text']} [{chunks[0]['source']}]" if chunks else "Not found in the documents."
    return _result("RAG", label, answer, sources, system, question,
                   json.dumps({"label": label, "answer": answer}), time.time() - t0)


def finetuned(uc, question, tuner):
    """A fine-tuned model has learnt the labels. It has NOT learnt your documents."""
    t0 = time.time()
    label, conf = tuner.predict(question)
    answer = f"Routed as {label} (confidence {conf:.0%})."
    system = "(fine-tuned model: the label set is in the weights, so the prompt can be short)"
    return _result("Fine-tuned", label, answer, [], system, question, answer, time.time() - t0)


def rag_plus_finetuned(uc, question, index, tuner, k=2, min_score=0.05):
    """Best of both: the fine-tuned model picks the label, RAG supplies the facts."""
    r = rag(uc, question, index, k=k, min_score=min_score)
    label, _ = tuner.predict(question)
    r.update(technique="RAG + fine-tuned", label=label)
    return r
