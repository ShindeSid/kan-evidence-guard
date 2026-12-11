"""A KAN inside a language model, trained jointly to answer and to predict whether its own answer is wrong.

This is the central architecture of the research idea:

    question -> transformer (with a KAN-based module inside) -> internal representation -+-> the answer (language-model loss)
                                                                                         +-> P(hallucination) (head on the same representation)

Qwen2.5-0.5B stays frozen except for small trainable parts, so it fits a 6 GB GPU:
  * LoRA on the attention projections of every layer (a standard, light way to adapt the model),
  * a small residual ADAPTER inserted after layer 18 of 24, so every later layer consumes its output,
  * a HEAD that reads the adapted state at the last prompt token and outputs P(the model's answer is wrong).

Three variants, trained with the same data, steps and seeds:
  lora         LoRA only, language-model loss only. No hallucination head; hallucination is read out afterwards by a probe.
  ffn_adapter  adapter = LayerNorm, Linear(d, 64), GELU, Linear(64, d); head = standard FFN.  Joint loss.
  kan_adapter  adapter = LayerNorm, KAN(d, 8), KAN(8, d); head = KAN head.                     Joint loss.
The two adapters have about the same number of parameters (115k against 129k).

Hallucination labels during training come from the BASE model's own answers (intrinsic_probe.py): was its answer to this question wrong?
At test time the tuned model also answers every test question itself, which gives labels for the tuned model's OWN mistakes, the quantity
that matters for "does the model know when it is wrong".

Metrics on held-out questions: closed-book answer accuracy, hallucination AUROC (head and a post-hoc logistic probe on the same representation,
against both label types), and the model's own token-confidence as a baseline.

Run (GPU environment):  python joint_kan_lm.py [--seeds 3] [--variants lora ffn_adapter kan_adapter]
Needs the output of:    INTRINSIC_MODEL=Qwen/Qwen2.5-0.5B INTRINSIC_N=10000 python intrinsic_probe.py generate
"""
import argparse
import json
import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import intrinsic_probe as ip
from config import DATA_DIR, ROOT
from kan import KANLinear
from models import KANHead, StandardFFNHead

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen2.5-0.5B"
ADAPT_AFTER = 18          # the adapter sits after this many transformer layers (of 24)
LAMBDA = 1.0              # weight of the hallucination loss in the joint objective
EPOCHS, BATCH, LR = 2, 16, 2e-4
N_TRAIN, N_VAL = 7000, 1000
DEVICE = "cuda"
RESULTS = ROOT / "results" / "kan_poc"
BASE_DIR = DATA_DIR / "intrinsic" / "Qwen2.5-0.5B"


# ------------------------------------------------------------------ modules inside the model
class FFNAdapter(nn.Module):
    def __init__(self, d, r=64):
        super().__init__()
        self.ln, self.down, self.up = nn.LayerNorm(d), nn.Linear(d, r), nn.Linear(r, d)
        nn.init.zeros_(self.up.weight)                       # the output layer starts at zero, so the adapter starts as an exact identity
        nn.init.zeros_(self.up.bias)

    def forward(self, h):
        return self.up(F.gelu(self.down(self.ln(h))))


class KANAdapter(nn.Module):
    def __init__(self, d, r=8):
        super().__init__()
        self.ln, self.k1, self.k2 = nn.LayerNorm(d), KANLinear(d, r, grid_size=5, spline_order=3), KANLinear(r, d, grid_size=5, spline_order=3)
        for w in (self.k2.base_weight, self.k2.spline_weight, self.k2.bias):      # same identity start as the FFN adapter
            nn.init.zeros_(w)

    def forward(self, h):
        x = self.k1(self.ln(h).reshape(-1, h.shape[-1]))
        return self.k2(x).reshape(h.shape)


def n_params(*mods):
    return int(sum(p.numel() for m in mods if m is not None for p in m.parameters() if p.requires_grad))


# ------------------------------------------------------------------ the joint model
class Joint:
    def __init__(self, variant: str, seed: int):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(seed)
        self.variant = variant
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEVICE)
        d = base.config.hidden_size
        self.model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        self.adapter = {"ffn_adapter": FFNAdapter(d), "kan_adapter": KANAdapter(d)}.get(variant)      # None for the LoRA-only variants
        self.head = {"ffn_adapter": StandardFFNHead(d, 32), "kan_adapter": KANHead(d, 32, grid_size=5, spline_order=3)}.get(variant)
        for m in (self.adapter, self.head):
            if m is not None:
                m.to(DEVICE)
        self.state = {}
        layer = self.model.base_model.model.model.layers[ADAPT_AFTER - 1]
        layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = (output[0] if is_tuple else output).float()
        if self.adapter is not None:
            h = h + self.adapter(h)
        self.state["h"] = h                                   # the representation the head and the probes read
        out = h.to(torch.bfloat16)
        return (out,) + tuple(output[1:]) if is_tuple else out

    def trainable(self):
        ps = [p for p in self.model.parameters() if p.requires_grad]
        for m in (self.adapter, self.head):
            if m is not None:
                ps += list(m.parameters())
        return ps

    # ---- training
    def encode_train(self, rows):
        ids, labels, plen = [], [], []
        for r in rows:
            p = self.tok(f"Question: {r['question']}\nAnswer:")["input_ids"]
            a = self.tok(" " + r["golds"][0] + "\n")["input_ids"]
            ids.append(p + a)
            labels.append([-100] * len(p) + a)
            plen.append(len(p))
        T = max(map(len, ids))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        x = torch.tensor([i + [pad] * (T - len(i)) for i in ids], device=DEVICE)
        y = torch.tensor([l + [-100] * (T - len(l)) for l in labels], device=DEVICE)
        mask = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in ids], device=DEVICE)
        return x, mask, y, torch.tensor(plen, device=DEVICE)

    def fit(self, train_rows, seed):
        self.model.train()
        for m in (self.adapter, self.head):
            if m is not None:
                m.train()
        opt = torch.optim.AdamW(self.trainable(), lr=LR, weight_decay=0.0)
        rng = np.random.default_rng(seed)
        steps = EPOCHS * ((len(train_rows) + BATCH - 1) // BATCH)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * max(0.05, 1 - s / steps))
        step, t0, log = 0, time.time(), []
        for epoch in range(EPOCHS):
            order = rng.permutation(len(train_rows))
            for b in range(0, len(order), BATCH):
                rows = [train_rows[i] for i in order[b:b + BATCH]]
                x, mask, y, plen = self.encode_train(rows)
                out = self.model(input_ids=x, attention_mask=mask, labels=y)
                loss, lm, bce = out.loss, out.loss.item(), 0.0
                if self.head is not None:
                    h = self.state["h"][torch.arange(len(rows), device=DEVICE), plen - 1]
                    wrong = torch.tensor([1.0 if r["base_wrong"] else 0.0 for r in rows], device=DEVICE)
                    bce_t = F.binary_cross_entropy_with_logits(self.head(h), wrong)
                    loss, bce = loss + LAMBDA * bce_t, bce_t.item()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.trainable(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 100 == 0:
                    log.append((step, lm, bce))
                    logger.info("  [%s] step %d/%d  LM loss %.3f  hallucination loss %.3f  (%.0fs)", self.variant, step, steps, lm, bce, time.time() - t0)
        return log

    # ---- evaluation
    @torch.no_grad()
    def states_and_answers(self, rows, generate: bool):
        """Last-prompt-token representation for each question and, if asked, the model's own greedy answer and its confidence."""
        self.model.eval()
        for m in (self.adapter, self.head):
            if m is not None:
                m.eval()
        self.tok.padding_side = "left"
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        H, answers, conf = [], [], []
        for b in range(0, len(rows), 48):
            batch = rows[b:b + 48]
            enc = self.tok([f"Question: {r['question']}\nAnswer:" for r in batch], return_tensors="pt", padding=True).to(DEVICE)
            if not generate:
                self.model(**enc)
                H.append(self.state["h"][:, -1].cpu())
                continue
            out = self.model.generate(**enc, max_new_tokens=ip.MAX_NEW, do_sample=False, output_scores=True, return_dict_in_generate=True, pad_token_id=pad)
            self.model(**enc)                                  # a plain forward pass to capture the prompt-last representation
            H.append(self.state["h"][:, -1].cpu())
            seqs = out.sequences[:, enc["input_ids"].shape[1]:]
            logp = torch.stack([torch.log_softmax(sc.float(), -1) for sc in out.scores], 1).gather(-1, seqs.unsqueeze(-1)).squeeze(-1)
            for i in range(len(batch)):
                text = self.tok.decode(seqs[i], skip_special_tokens=True)
                ans = text.split("\n")[0].strip()
                n = max(1, len(self.tok(ans)["input_ids"]))
                answers.append(ans)
                conf.append(logp[i, :n].mean().item())
        self.tok.padding_side = "right"
        return torch.cat(H).numpy(), answers, np.array(conf)

    @torch.no_grad()
    def head_probability(self, H):
        if self.head is None:
            return None
        return torch.sigmoid(self.head(torch.tensor(H, device=DEVICE))).cpu().numpy()


# ------------------------------------------------------------------ experiment
def load_rows():
    parts = sorted(BASE_DIR.glob("part_*.json"))
    rows = []
    for p in parts:
        for m in json.loads(p.read_text(encoding="utf-8")):
            rows.append({"question": m["question"], "golds": m["golds"], "base_wrong": not m["correct"], "base_answer": m["answer"]})
    return rows


def auroc(y, s):
    return float(roc_auc_score(y, s)) if 0 < np.sum(y) < len(y) else float("nan")


def run_one(variant: str, seed: int, train, val, test):
    t0 = time.time()
    m = Joint(variant, seed)
    pars = {"adapter": n_params(m.adapter), "head": n_params(m.head), "lora": n_params(m.model)}
    log = m.fit(train, seed)
    # the model answers the test questions itself: this gives labels for ITS OWN mistakes
    Hte, ans, conf = m.states_and_answers(test, generate=True)
    own_wrong = np.array([not ip.is_correct(a, r["golds"]) for a, r in zip(ans, test)], dtype=float)
    base_wrong = np.array([r["base_wrong"] for r in test], dtype=float)
    res = {"variant": variant, "seed": seed, "params": pars, "answer_accuracy": float(1 - own_wrong.mean()),
           "base_model_accuracy_on_test": float(1 - base_wrong.mean()), "train_log": log,
           "auroc_confidence_vs_own": auroc(own_wrong, -conf)}
    p = m.head_probability(Hte)
    if p is not None:
        res["auroc_head_vs_own"], res["auroc_head_vs_base"] = auroc(own_wrong, p), auroc(base_wrong, p)
    if variant == "lora_posthoc":
        # control: language-model loss only, then post-hoc FFN and KAN heads on the tuned model's states. Isolates what the hallucination loss adds.
        from train import predict_proba, train_head
        Htr_f, _, _ = m.states_and_answers(train, generate=False)
        Hva_f, _, _ = m.states_and_answers(val, generate=False)
        ytr_f = np.array([r["base_wrong"] for r in train], dtype=np.float32)
        yva_f = np.array([r["base_wrong"] for r in val], dtype=np.float32)
        for kind, make in (("ffn", lambda: StandardFFNHead(Htr_f.shape[1], 32)), ("kan", lambda: KANHead(Htr_f.shape[1], 32, grid_size=5, spline_order=3))):
            head, _ = train_head(make(), Htr_f, ytr_f, Hva_f, yva_f, epochs=30, lr=2e-3, batch_size=256, seed=seed)
            q = predict_proba(head, Hte)
            res[f"auroc_posthoc_{kind}_vs_own"], res[f"auroc_posthoc_{kind}_vs_base"] = auroc(own_wrong, q), auroc(base_wrong, q)
    # post-hoc logistic probe on the same representation, trained on the training questions
    Htr, _, _ = m.states_and_answers(train[:4000], generate=False)
    ytr = np.array([r["base_wrong"] for r in train[:4000]], dtype=float)
    sc = StandardScaler().fit(Htr)
    lr = LogisticRegression(max_iter=2000, C=0.05).fit(sc.transform(Htr), ytr)
    q = lr.predict_proba(sc.transform(Hte))[:, 1]
    res["auroc_probe_vs_own"], res["auroc_probe_vs_base"] = auroc(own_wrong, q), auroc(base_wrong, q)
    res["seconds"] = time.time() - t0
    logger.info("%s seed %d: accuracy %.3f | head vs own %s | probe vs own %.3f | confidence vs own %.3f | %.0fs", variant, seed, res["answer_accuracy"],
                f"{res['auroc_head_vs_own']:.3f}" if p is not None else "n/a", res["auroc_probe_vs_own"], res["auroc_confidence_vs_own"], res["seconds"])
    del m
    torch.cuda.empty_cache()
    return res


def frozen_baseline(train, val, test, seeds):
    """The control that decides what joint training is worth: post-hoc FFN and KAN heads trained on the FROZEN base model's state
    (a fresh LoRA starts as an exact identity, so this is the untouched base model), on the same questions, split and labels as the joint
    runs. If the jointly trained heads are no better than these, the gain over a linear probe comes from the head being non-linear, not
    from training the model jointly."""
    from train import predict_proba, train_head
    m = Joint("lora", 0)
    Htr, _, _ = m.states_and_answers(train, generate=False)
    Hva, _, _ = m.states_and_answers(val, generate=False)
    Hte, _, _ = m.states_and_answers(test, generate=False)
    ytr = np.array([r["base_wrong"] for r in train], dtype=np.float32)
    yva = np.array([r["base_wrong"] for r in val], dtype=np.float32)
    yte = np.array([r["base_wrong"] for r in test], dtype=np.float32)
    out = []
    for seed in range(seeds):
        row = {"seed": seed}
        for kind, make in (("ffn", lambda: StandardFFNHead(Htr.shape[1], 32)), ("kan", lambda: KANHead(Htr.shape[1], 32, grid_size=5, spline_order=3))):
            head, _ = train_head(make(), Htr, ytr, Hva, yva, epochs=30, lr=2e-3, batch_size=256, seed=seed)
            row[f"auroc_{kind}_vs_base"] = auroc(yte, predict_proba(head, Hte))
        sc = StandardScaler().fit(Htr)
        lr = LogisticRegression(max_iter=2000, C=0.05).fit(sc.transform(Htr), ytr)
        row["auroc_linear_vs_base"] = auroc(yte, lr.predict_proba(sc.transform(Hte))[:, 1])
        out.append(row)
        logger.info("frozen base model, seed %d: FFN head %.3f | KAN head %.3f | linear probe %.3f", seed, row["auroc_ffn_vs_base"], row["auroc_kan_vs_base"], row["auroc_linear_vs_base"])
    (RESULTS / "joint_frozen_baseline.json").write_text(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=["lora", "ffn_adapter", "kan_adapter"], help="also: lora_posthoc (LM loss only, then post-hoc heads)")
    ap.add_argument("--limit", type=int, default=0, help="use only this many questions (for a quick test)")
    ap.add_argument("--frozen-baseline", action="store_true", help="only run the control: post-hoc heads on the frozen base model")
    a = ap.parse_args()
    rows = load_rows()
    if a.limit:
        rows = rows[:a.limit]
    n_tr, n_va = (N_TRAIN, N_VAL) if not a.limit else (int(0.6 * len(rows)), int(0.1 * len(rows)))
    train, val, test = rows[:n_tr], rows[n_tr:n_tr + n_va], rows[n_tr + n_va:]
    logger.info("%d train, %d validation, %d test questions; base model wrong on %.1f%% of the test questions", len(train), len(val), len(test),
                100 * np.mean([r["base_wrong"] for r in test]))
    if a.frozen_baseline:
        frozen_baseline(train, val, test, a.seeds)
        return
    path = RESULTS / ("joint_kan_lm.json" if not a.limit else "joint_kan_lm_test.json")
    results = json.loads(path.read_text()) if path.exists() else []
    done = {(r["variant"], r["seed"]) for r in results}
    for seed in range(a.seeds):
        for variant in a.variants:
            if (variant, seed) in done:
                continue
            results.append(run_one(variant, seed, train, val, test))
            path.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
