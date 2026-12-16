# AI Technique Studio: prompting vs RAG vs fine-tuning (guided lab)

A Streamlit app that solves one business problem three ways and measures each one on the same questions.
Four industry use cases are included. It runs on any laptop with **no GPU and no API keys**.

| Use case | Industry | Labels the model must pick | Facts it must quote |
|---|---|---|---|
| Invoice compliance | Finance and procurement | `RATE_ABOVE_CONTRACT`, `LATE_INVOICE`, `FREIGHT_NOT_ALLOWED`, `DUPLICATE`, `OK` | Contract rates, invoicing deadline, freight rule |
| HR leave policy | Human resources | `CASUAL_LEAVE`, `SICK_LEAVE`, `EARNED_LEAVE`, `WORK_FROM_HOME` | Leave days, certificates, carry-forward |
| IT service desk | IT operations | `P1_OUTAGE`, `P2_SECURITY`, `P3_ACCESS`, `P4_HOW_TO` | KB first steps, response times |
| Contract clause risk | Legal and risk | `LIABILITY_HIGH`, `IP_HIGH`, `RENEWAL_MEDIUM`, `PAYMENT_LOW` | Playbook positions |

## Run it in VS Code (5 minutes)

1. Unzip, then **File → Open Folder** → `ai-technique-studio`.
2. Open a terminal (**Terminal → New Terminal**) and run:

   **Windows**
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env
   streamlit run app.py
   ```
   **macOS / Linux**
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   streamlit run app.py
   ```
   Or just run `run.bat` (Windows) or `./run.sh` (macOS / Linux).
3. The app opens at http://localhost:8501. You can also press **F5** and pick **Run the lab app (Streamlit)**.

Needs Python 3.10 or newer.

## The lab

Follow **docs/LAB_GUIDE.md**. Each page has a 🧪 Lab panel with the steps and checkpoints:

| Page | You do | You learn |
|---|---|---|
| Home | Pick a use case, read the problem | Define the task before picking a technique |
| 1 Prompting | Zero-shot vs few-shot, edit the prompt | A prompt fixes the format, not the facts |
| 2 RAG | Chunk, retrieve, answer, change a document | RAG supplies current facts with a source |
| 3 Fine-tuning | Train on examples, plot a learning curve | Fine-tuning fixes labels, not facts |
| 4 Compare | All techniques on the same questions | Trade-offs in quality and cost; why combine |
| 5 Decide and report | Decision guide, download the report | How to justify a technique to a client |

## Day 2 Colab demos

Ten step-by-step Colab notebooks (no keys needed) are in [`day2-colab-demos/`](day2-colab-demos/README.md), each with an **Open in Colab** link.

## Day 2 bridge sample (Node + Python)

[`day2-bridge-sample/`](day2-bridge-sample/README.md): Express `/api/ask` calling a Python agent with SLM-first, LLM-fallback routing, with run steps, exercises and the Day 2 commit-and-submit checklist. Practice only; Day 2 is evaluated in your capstone repo.

## Capstone blueprint

[`docs/CAPSTONE_BLUEPRINT.md`](docs/CAPSTONE_BLUEPRINT.md): how to start and build any of the 11 capstone projects (structure, endpoints, day-by-day build, panel).

## Model modes (set in `.env`)

| `LLM_MODE` | What it does | Needs |
|---|---|---|
| `mock` (default) | Predictable built-in behaviour, so every learner sees the same lesson | Nothing |
| `azure` | Real Azure OpenAI model for prompting and RAG | `AZURE_OPENAI_*` values |
| `local` | Any OpenAI-compatible server: Ollama, vLLM, LM Studio | A running server |

Fine-tuning on page 3 has two modes. **Fast** trains a small classifier in about a second. **Real LoRA** fine-tunes a small language model and takes 5–10 minutes on a CPU.

**Optional extras:** `pip install -r requirements-finetune.txt` (about 2 GB, because of PyTorch) adds real LoRA fine-tuning **and** real embeddings for RAG (all-MiniLM-L6-v2). Without it, RAG uses TF-IDF keyword retrieval, which still finds the right document for 88–100% of the built-in questions.

## Project layout

```
app.py                     Home page
pages/                     1_Prompting · 2_RAG · 3_Fine_tuning · 4_Compare · 5_Decide_and_report
core/
  config.py                Settings from .env
  usecases.py              Loads a use-case folder
  llm.py                   One chat() for mock / Azure / local, token and cost estimates
  techniques.py            zero_shot, few_shot, rag, finetuned, rag_plus_finetuned
  rag.py                   Chunking, embeddings (MiniLM or TF-IDF fallback), retrieval
  finetune.py              FastTuner, LoraTuner, learning curve
  evaluate.py              Same scoring for every technique
  lab.py, ui.py            Lab checkpoints, notes, report, shared sidebar
usecases/<name>/           config.yaml · docs/*.md · train.jsonl · eval.jsonl
scripts/make_data.py       Regenerates all use-case data
tests/test_core.py         pytest: the lab's lessons, pinned as tests
docs/                      LAB_GUIDE · HOW_IT_WORKS · ADD_YOUR_USECASE
```

## Tests

```
pytest -q
```
26 tests check every use case: for example, that zero-shot never uses the label set, that RAG gets the facts, that fine-tuning beats few-shot on labels, and that editing a document changes the answer.

## Notes

- Mock mode is a teaching tool. Its answers come from simple rules so the lesson is the same on every machine. Switch to `azure` or `local` to see a real model; the numbers will differ, and the pattern usually holds.
- Costs use example prices from `.env`. Check current pricing before quoting any figure.
