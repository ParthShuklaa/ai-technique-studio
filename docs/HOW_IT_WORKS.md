# How the code works

Every technique returns the same result shape, and every result is scored the same way.
That is what makes the comparison fair.

```
question ──► technique ──► {label, answer, sources, prompt, tokens_in, tokens_out, seconds}
                                   │
                                   ▼
                    evaluate.score_row(result, expected)
          valid_label · label_correct · fact_correct · source_found · cost
```

## 1. Prompting: `core/techniques.py`
- `zero_shot_system()` builds the instruction only.
- `few_shot_system()` adds the allowed labels and three examples from `train.jsonl`.
- In live mode both prompts go to `llm.chat()`. In mock mode, simple rules stand in for the model.

## 2. RAG: `core/rag.py` + `techniques.rag()`
1. `chunk_documents()` splits each document into chunks of about N words, on sentence boundaries.
2. `Embedder` turns chunks into vectors with all-MiniLM-L6-v2, or TF-IDF if the model can't download.
3. `RagIndex.retrieve()` scores every chunk against the question (cosine similarity) and keeps the top-K above a minimum score.
4. `rag_system()` puts those chunks in the prompt with the rule: answer only from the context, name the source.

In production, step 2–3 is a vector database such as Azure AI Search, pgvector or MongoDB Atlas Vector Search.

## 3. Fine-tuning: `core/finetune.py`
- `FastTuner` learns question → label with a TF-IDF + logistic-regression classifier. It shows the effect of training on examples in about a second.
- `LoraTuner` is a real LoRA fine-tune of a small language model:
  - prompt = system + question, answer = `{"label": "..."}`
  - loss is computed on the answer tokens only (prompt labels set to -100)
  - LoRA adapters on the attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`); about 1–6% of the weights train
  - the adapter is saved to `adapters/<usecase>-lora` and can be served on vLLM with `--enable-lora`

## 4. Evaluation: `core/evaluate.py`
- `label_correct`: exact match with the expected label.
- `fact_correct`: the expected key fact appears in the answer.
- `source_found`: the expected document was retrieved (RAG only).
- `cost ₹ per 1,000`: estimated tokens × example prices from `.env`.

## 5. Switching to a real model: `core/llm.py`
`chat()` uses the OpenAI SDK. `LLM_MODE=azure` uses `AzureOpenAI`; `LLM_MODE=local` uses `OpenAI(base_url=...)`
for Ollama or vLLM. The rest of the code doesn't change.
