"""Score any technique on the use case's evaluation set. Same questions, same scoring, every run."""
import pandas as pd

from core import llm


def score_row(result, row, labels):
    answer = (result["answer"] or "").lower()
    return {
        "question": row["question"],
        "expected_label": row["label"],
        "label": result["label"],
        "valid_label": result["label"] in labels,       # did it use our label set at all?
        "label_correct": result["label"] == row["label"],
        "fact_correct": row["fact"].lower() in answer,   # did the answer contain the key fact?
        "source_found": row["source"] in result["sources"],
        "tokens_in": result["tokens_in"],
        "tokens_out": result["tokens_out"],
        "cost_inr": llm.cost_inr(result["tokens_in"], result["tokens_out"]),
        "seconds": result["seconds"],
        "answer": result["answer"],
    }


def run_eval(technique_fn, uc, **kwargs):
    rows = [score_row(technique_fn(uc, r["question"], **kwargs), r, uc.labels) for r in uc.eval]
    return pd.DataFrame(rows)


def summarise(df, name):
    return {
        "technique": name,
        "valid label %": int(round(100 * df.valid_label.mean())),
        "label correct %": int(round(100 * df.label_correct.mean())),
        "fact correct %": int(round(100 * df.fact_correct.mean())),
        "avg tokens in": int(round(df.tokens_in.mean())),
        "cost ₹ per 1,000": float(round(1000 * df.cost_inr.mean(), 2)),
        "avg seconds": float(round(df.seconds.mean(), 3)),
    }
