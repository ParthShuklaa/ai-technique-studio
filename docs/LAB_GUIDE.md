# Lab guide: prompting vs RAG vs fine-tuning

**Time:** about 75 minutes · **You need:** the app running (see README) · **You submit:** the lab report from page 5

Work through the pages in order. Each page has a 🧪 Lab panel at the top. Its checkpoints turn ✅ as you go,
and the sidebar shows your progress out of 10.

---

## 0 · Home (5 min)

1. In the sidebar, type your name and pick a use case. Your trainer may assign one.
2. Read the problem. Note the two things every answer must do: **pick one label** and **give the key fact**.
3. Open **Read the documents** and **See 5 evaluation questions**.
4. Click **I've read the problem**.

> ✅ Checkpoint: *Picked a use case and read the problem*

---

## 1 · Prompting (15 min)

1. Pick a question and click **Run on one question**. Compare the zero-shot and few-shot answers. Open **See the full prompt**.
2. Click **Score zero-shot**, then **Score few-shot**.
3. In the prompt editor, add a new line: `Allowed labels:` followed by every label from the Home page. Click **Score my edited prompt**.
4. Compare the three rows in the table.

**Questions to answer**
- What happened to **valid label %** when you listed the labels?
- Did **fact correct %** move for any prompt? Why not?

> ✅ Checkpoints: *zero-shot run · few-shot run · prompt edited*

---

## 2 · RAG (20 min)

1. Read the chunks in **Step 1**. Move the **chunk size** slider and see how the chunks change.
2. In **Step 2**, pick a question. Read the retrieved chunks, their scores and the grounded answer.
3. Type a question that is **not** about the documents (for example, about lunch). What does RAG do?
4. Click **Score RAG**. Compare it with the prompting rows.
5. In **Step 4**, change one fact in a document (a rate, a number of days, a response time). Click **Save and re-index**, then ask the matching question again in Step 2.
6. Click **Restore original documents** when you're done.

**Questions to answer**
- Which column went up compared with prompting? Which one didn't?
- How long did it take for the changed fact to show up in answers? What would the same change cost with fine-tuning?

> ✅ Checkpoints: *RAG run · document changed*

---

## 3 · Fine-tuning (15 min)

1. Look at the training data: questions with the right label, and no documents.
2. Keep **Fast** mode. Set **Training examples** to 8 and click **Fine-tune**. Note the label correct %.
3. Set it to the maximum and click **Fine-tune** again.
4. Click **Plot the learning curve**.
5. Open **Questions it labelled wrongly** and read the wording of the misses.
6. *(Optional, if your trainer says so)* Install `requirements-finetune.txt` and run **Real LoRA**. Watch the loss fall, and note the share of parameters trained.

**Questions to answer**
- How many examples were enough? What helps more after that?
- Why is **fact correct %** still zero after fine-tuning?

> ✅ Checkpoints: *fine-tuned a model · plotted the learning curve*

---

## 4 · Compare (10 min)

1. Click **Run the comparison**.
2. Find the best technique for **labels**, the best for **facts**, and the cheapest.
3. Explain why **RAG + fine-tuned** wins on both.
4. In the per-question view, find a question where every technique failed. Why did it fail?

> ✅ Checkpoint: *compared all techniques*

---

## 5 · Decide and report (10 min)

1. Answer the four questions for your use case and click **Show my recommendation**.
2. Check the recommendation against your table from page 4. Do you agree?
3. Write your recommendation in one or two lines, in words a client would understand.
4. Click **Download lab report** and submit the file.

> ✅ Checkpoint: *chose a technique*

---

## Stretch tasks

- Pick a second use case in the sidebar and run page 4 again. Does the same pattern hold?
- Set `LLM_MODE=local` (Ollama) or `azure` in `.env`, restart, and rerun pages 1 and 2 with a real model.
- In `usecases/<name>/train.jsonl`, add 10 examples written the way real users write, then rerun page 3.
- Follow `docs/ADD_YOUR_USECASE.md` to add a use case from your own work.
