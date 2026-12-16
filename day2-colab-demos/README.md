# Day 2 Colab demos

Click **Open in Colab**, then **Runtime → Run all**. No API keys are needed: every notebook has a mock mode.
Notebooks marked 🟢 GPU run best on **Runtime → Change runtime type → T4 GPU**.

| # | Notebook | What it shows | Runtime | Open |
|---|---|---|---|---|
| 1 | Core AI concepts | Tokens and cost, temperature, embeddings, attention, context window | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Demo1_Core_AI_Concepts.ipynb) |
| 2 | Fine-tune an SLM with LoRA, serve on vLLM | Dataset, LoRA adapters, training loss, before/after scores | 🟢 GPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Model_Training_FineTuning_LoRA.ipynb) |
| 3 | Azure fine-tuning vs Colab LoRA | JSONL, validation, job, deployment, side-by-side comparison | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Azure_FineTuning_vs_Colab_LoRA.ipynb) |
| 4 | RAG step by step | Chunk, embed, retrieve, cite; update a document without retraining | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_RAG_Step_by_Step.ipynb) |
| 5 | RAG vs Graph RAG (HR) | Knowledge graph from text, multi-hop retrieval, communities | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/RAG_vs_GraphRAG_HR_Step_by_Step.ipynb) |
| 6 | SLM vs LLM and the router | Comparison CSV, router threshold sweep, decision note | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Demo3_4_SLM_vs_LLM_Router.ipynb) |
| 7 | Real SLMs in Colab | Qwen 0.5B / 1.5B, Phi-3.5-mini: accuracy, latency, memory, 4-bit | 🟢 GPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_SLM_Real_Models_in_Colab.ipynb) |
| 8 | vLLM, OpenAI-compatible | base_url switch, streaming, continuous batching | 🟢 GPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Demo2_vLLM_OpenAI_Compatible.ipynb) |
| 9 | vLLM structured output + LCEL fallbacks | JSON schema output, SLM → LLM fallback, parallel steps | 🟢 GPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_vLLM_Structured_Output_and_LCEL_Fallbacks.ipynb) |
| 10 | LCEL multi-chain | classify → retrieve → summarise, step trace, batch | CPU | [Open in Colab](https://colab.research.google.com/github/ParthShuklaa/ai-technique-studio/blob/main/day2-colab-demos/Day2_Demo5_LCEL_Multi_Chain.ipynb) |

Mock mode uses simulated model behaviour so every learner sees the same lesson. Switch the `MODE` / `RUN_*` flags at the top of a notebook to use real models; your numbers will differ.

**Save your own copy:** File → Save a copy in Drive, before you change anything.
