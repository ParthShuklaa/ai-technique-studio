"""Fine-tuning: teach a model the label set from labelled examples.

Two modes, same data, same evaluation:
  FastTuner : trains in about a second on CPU. A small text classifier learns the labels
              from train.jsonl. Use it in class to see the effect of fine-tuning instantly.
  LoraTuner : a real LoRA fine-tune of a small language model (SmolLM2-135M by default).
              Needs: pip install -r requirements-finetune.txt  (torch, transformers, peft).
              About 5-10 minutes on a laptop CPU, 1-2 minutes on a GPU.
"""
import json
import random
import time

import numpy as np


class FastTuner:
    kind = "fast"

    def __init__(self, labels):
        self.labels = labels
        self.model = None
        self.history = []

    def train(self, rows, n_examples=None, epochs=None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        rows = rows[:n_examples] if n_examples else rows
        t0 = time.time()
        self.model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                   LogisticRegression(max_iter=2000, C=10))
        self.model.fit([r["question"] for r in rows], [r["label"] for r in rows])
        self.seconds = time.time() - t0
        self.n_trained = len(rows)
        return self

    def predict(self, question):
        if self.model is None:
            raise RuntimeError("Train the model first")
        probs = self.model.predict_proba([question])[0]
        i = int(np.argmax(probs))
        return self.model.classes_[i], float(probs[i])


def learning_curve(labels, train_rows, eval_rows, sizes=(8, 20, 50, 100, 200)):
    """Accuracy on the evaluation set as the training set grows."""
    out = []
    for n in sizes:
        n = min(n, len(train_rows))
        rows = train_rows[:n]
        if len({r["label"] for r in rows}) < 2:
            continue
        t = FastTuner(labels).train(rows)
        acc = np.mean([t.predict(e["question"])[0] == e["label"] for e in eval_rows])
        out.append({"training_examples": n, "accuracy": round(float(acc), 3)})
    return out


class LoraTuner:
    """Real LoRA fine-tune of a small causal language model."""
    kind = "lora"

    def __init__(self, labels, base_model="HuggingFaceTB/SmolLM2-135M-Instruct", system_prompt=""):
        self.labels, self.base_model = labels, base_model
        self.system = system_prompt or ("Classify the request. Reply with JSON only: {\"label\": \"...\"}. "
                                        "Allowed labels: " + ", ".join(labels))
        self.history = []

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(self.base_model)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.base_model, torch_dtype=torch.float32).to(self.device)

    def _prompt(self, question):
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": question}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def train(self, rows, steps=80, batch_size=8, lr=5e-4, rank=8, on_step=None):
        from peft import LoraConfig, get_peft_model
        self._load()
        torch = self.torch
        enc = []
        for r in rows:
            p = self.tok(self._prompt(r["question"]), add_special_tokens=False)["input_ids"]
            a = self.tok(json.dumps({"label": r["label"]}) + self.tok.eos_token, add_special_tokens=False)["input_ids"]
            enc.append((p + a, [-100] * len(p) + a))          # loss only on the answer
        self.model = get_peft_model(self.model, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
        total = sum(p.numel() for p in self.model.parameters())
        self.trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.trainable_share = self.trainable / total
        opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.model.train()
        rnd = random.Random(0)
        for step in range(1, steps + 1):
            batch = rnd.sample(enc, min(batch_size, len(enc)))
            L = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [self.tok.pad_token_id] * (L - len(x)) for x, _ in batch]).to(self.device)
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch]).to(self.device)
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch]).to(self.device)
            loss = self.model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
            self.history.append(float(loss.item()))
            if on_step:
                on_step(step, steps, float(loss.item()))
        self.model.eval()
        return self

    def predict(self, question):
        torch = self.torch
        ids = self.tok(self._prompt(question), return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=20, do_sample=False, pad_token_id=self.tok.pad_token_id)
        text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            label = json.loads(text[text.index("{"): text.rindex("}") + 1]).get("label", text.strip())
        except Exception:
            label = text.strip()[:40]
        return label, 1.0

    def save(self, path):
        self.model.save_pretrained(path)
