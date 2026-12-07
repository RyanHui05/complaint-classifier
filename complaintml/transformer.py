"""Fine-tuned transformer classifier (DistilRoBERTa-base) on the GPU.

Long narratives keep their first 128 and last 126 tokens ("head + tail" truncation): consumers usually say what
the product is at the start and what they want at the end.
"""
from __future__ import annotations

import json, math, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE = "distilbert/distilroberta-base"
HEAD, TAIL = 128, 126


def encode(tok, texts, head=HEAD, tail=TAIL):
    ids = tok(list(texts), add_special_tokens=False, truncation=True, max_length=4096)["input_ids"]
    out = []
    for x in ids:
        if len(x) > head + tail:
            x = x[:head] + x[-tail:]
        out.append([tok.cls_token_id] + x + [tok.sep_token_id])
    return out


def collate(batch, pad_id):
    ids = [b[0] for b in batch]
    n = max(len(x) for x in ids)
    inp = torch.full((len(ids), n), pad_id, dtype=torch.long)
    att = torch.zeros((len(ids), n), dtype=torch.long)
    for i, x in enumerate(ids):
        inp[i, : len(x)] = torch.tensor(x)
        att[i, : len(x)] = 1
    y = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return inp, att, y


class TransformerClassifier:
    def __init__(self, n_labels, path=None, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = path or BASE
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=n_labels).to(self.device)

    @torch.no_grad()
    def logits(self, texts, batch_size=64) -> np.ndarray:
        """Batched inference, shortest texts first. On a CUDA out-of-memory error the batch size is halved and the
        batch retried (the laptop GPU is shared with the display, so free memory varies)."""
        self.model.eval()
        enc = encode(self.tok, texts)
        order = np.argsort([len(x) for x in enc])            # sort by length: far less padding
        out = np.zeros((len(enc), self.model.config.num_labels), dtype=np.float32)
        s = 0
        while s < len(enc):
            idx = order[s: s + batch_size]
            inp, att, _ = collate([(enc[i], 0) for i in idx], self.tok.pad_token_id)
            try:
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    lg = self.model(input_ids=inp.to(self.device), attention_mask=att.to(self.device)).logits
                out[idx] = lg.float().cpu().numpy()
                s += len(idx)
            except (torch.OutOfMemoryError, torch.AcceleratorError) as e:
                if "out of memory" not in str(e) or batch_size == 1:
                    raise
                torch.cuda.empty_cache()
                batch_size //= 2
        return out

    def fit(self, texts, y, val_texts, val_y, epochs=2, batch_size=32, lr=3e-5, evals_per_epoch=4, log=print,
            score=None, save_to=None, seed=0):
        """Train; evaluate on validation `evals_per_epoch` times per epoch and keep the best weights by `score`."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        enc = encode(self.tok, texts)
        data = list(zip(enc, np.asarray(y).tolist()))
        steps_per_epoch = math.ceil(len(data) / batch_size)
        total = steps_per_epoch * epochs
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
        eval_every = max(1, steps_per_epoch // evals_per_epoch)
        best, history, step, t0 = -1.0, [], 0, time.time()
        for ep in range(epochs):
            perm = rng.permutation(len(data))
            # bucket by length inside shuffled blocks of 50 batches: less padding, still random order
            blocks = [perm[i: i + 50 * batch_size] for i in range(0, len(perm), 50 * batch_size)]
            batches = []
            for b in blocks:
                b = sorted(b, key=lambda i: len(data[i][0]))
                batches += [b[i: i + batch_size] for i in range(0, len(b), batch_size)]
            rng.shuffle(batches)
            for bidx in batches:
                self.model.train()
                inp, att, yy = collate([data[i] for i in bidx], self.tok.pad_token_id)
                with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                    loss = self.model(input_ids=inp.to(self.device), attention_mask=att.to(self.device),
                                      labels=yy.to(self.device)).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % eval_every == 0 or step == total:
                    vl = self.logits(val_texts)
                    sc = score(val_y, vl.argmax(1))
                    history.append({"step": step, "epoch": round(step / steps_per_epoch, 2), "loss": float(loss),
                                    "val_score": sc, "minutes": round((time.time() - t0) / 60, 1)})
                    log(json.dumps(history[-1]))
                    if sc > best and save_to:
                        best = sc
                        self.model.save_pretrained(save_to)
                        self.tok.save_pretrained(save_to)
        return history
