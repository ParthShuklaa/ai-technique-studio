# Add your own use case

A use case is just a folder. The app finds it automatically.

```
usecases/my_usecase/
├── config.yaml     title, industry, problem, labels, cues for mock mode
├── docs/*.md       the documents RAG reads (one topic per file)
├── train.jsonl     {"question": "...", "label": "..."}  one per line, 30+ per label
└── eval.jsonl      {"question": "...", "label": "...", "fact": "...", "source": "file.md"}
```

## Steps

1. Copy `usecases/hr_leave_policy` to `usecases/my_usecase`.
2. Edit `config.yaml`:
   - `labels`: your label codes.
   - `few_shot_cues`: a few words that point to a label (mock mode only). Leave some labels out on purpose, so fine-tuning has something to win.
   - `zero_shot_cues`: the informal labels a model might invent without guidance (mock mode only).
   - `default_label`, `generic_answer`.
3. Replace `docs/*.md` with your documents. Use plain wording that matches how people ask.
4. Write `train.jsonl` (30–50 examples per label) and `eval.jsonl` (5 per label). In `eval.jsonl`, include
   some phrasings that are **not** in the training data, so the test is honest.
5. Restart the app and pick your use case in the sidebar.
6. Run `pytest -q` to check it meets the same bar as the built-in use cases.

You can also add your use case to `scripts/make_data.py` and generate the files from templates.
