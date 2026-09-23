# Explainable AI with KAN for Hallucination-Aware LLMs — PoC

Tests one specific slice of a larger research hypothesis: **does replacing a standard Transformer-FFN-style
classification head with a Kolmogorov-Arnold Network (KAN) head change how well a frozen language-model
representation predicts whether a generated answer is hallucinated — and does it change how trustworthy that
prediction's confidence is?**

Both heads read the exact same frozen DistilBERT embedding of a `(question, answer)` pair and have the same
depth; the only difference is that the FFN head applies a fixed activation to a learned linear map, while the
KAN head learns an entire function per input-output edge (B-spline based). See `poc/kan.py` for the from-scratch
KAN layer implementation and `results/report.html` for the full write-up with every number and plot explained.

## Project structure

```
poc/
  config.py             # central Config dataclass (seed, n_rows, hidden_dim, grid_size, ...)
  download_data.py      # fetches HaluEval QA data from GitHub, caches locally
  data.py                # leak-safe train/val/test splits + the grounded-classifier overlap features
                          # (overlap_feature, sentence_overlap_feature, and their scaled variants)
  encode.py              # frozen DistilBERT encoding, ALL 6 layers extracted + cached in one pass
  kan.py                 # KANLinear: from-scratch B-spline Kolmogorov-Arnold layer
  models.py              # StandardFFNHead vs KANHead, incl. extra_dim (keeps overlap features out of
                          # the embedding's LayerNorm so a single scalar isn't scale-diluted)
  train.py               # training loop (best-val-loss checkpointing)
  metrics.py             # accuracy/F1/AUROC/PR-AUC + calibration (ECE, Brier, reliability bins)
  visualize.py            # all plots (metric bars, calibration, reliability diagram, KAN function shapes, ablations)
  explain.py              # per-prediction KAN explanation (which edge drove THIS specific score)
  run_poc.py              # quick single headline run (ORIGINAL non-grounded PoC): data -> encode -> train -> report.html
  experiments.py          # full ablation suite (ORIGINAL PoC): layer-wise probing, param-matched
                          # fairness check, multi-seed rigor -- WARNING: overwrites checkpoints/ with
                          # the original non-grounded heads; see "Two classifiers share checkpoints/" below
  confound_check.py       # quantifies the HaluEval length confound (right_answer vs hallucinated_answer)
  report.py                # builds the self-contained HTML report from real run numbers
  diverse_data.py           # hand-curated, confound-free grounded dataset (176 facts, ~70 topics, ~25
                            # question patterns) + WRAPPERS for confound-free length variation
  generate_short_forms.py   # one-time: Gemini-generated short-phrase answer variants -> data/short_forms.json
  train_diverse.py          # trains/validates the GROUNDED classifier app.py actually serves; run this
                            # (not experiments.py) to rebuild the live demo's checkpoints
  app.py                    # interactive local demo (Flask) -- grounded fact-checking against
                            # user-supplied context, Gemini-generated live answers, per-prediction KAN explanation
  tests/                     # pytest suite (KAN math, calibration metrics, data-leakage checks, overlap
                            # features, extra_dim architecture, diverse-data pipeline)
data/                        # HaluEval cache, DistilBERT embedding cache, short_forms.json (gitignored)
results/                     # generated plots + report.html (gitignored contents regenerate on every run)
experiments/                 # raw ablation results as JSON (gitignored, regenerates)
checkpoints/                 # saved FFN/KAN head weights + config -- see note below on what's live
```

### Two classifiers share `checkpoints/`

`experiments.py` (original PoC, raw HaluEval pairs) and `train_diverse.py` (grounded classifier, what
`app.py` actually serves) both write to `checkpoints/{ffn,kan}_head.pt` + `config.json`. **Whichever ran
most recently is what the live demo uses** -- `app.py` reads `config.json`'s `"grounded"` flag and adapts
its whole UI/inference path automatically, but running `experiments.py` after `train_diverse.py` will
silently revert the demo to the original non-grounded classifier (with its known length/style-confound
caveat) until you rerun `train_diverse.py`. If you just want to see the ablation *numbers* without
touching the live demo, `run_poc.py` and `confound_check.py` are read-only with respect to checkpoints/
(they only read `config.json` for hyperparameters, never write it).

## Setup

```bash
pip install -r requirements.txt
```

Windows + Anaconda note: if you hit `OMP: Error #15` (duplicate OpenMP runtime), set this before every command below:

```bash
# Git Bash
export KMP_DUPLICATE_LIB_OK=TRUE
```
```powershell
# PowerShell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

**For the grounded classifier's live demo generator** (optional — the demo works fine without it if you
type your own answers): set a `GEMINI_API_KEY` environment variable with a key from
[aistudio.google.com/apikey](https://aistudio.google.com/apikey) (free tier is fine). Also used by
`generate_short_forms.py` if you ever want to regenerate the short-phrase answer cache. Defaults to
`gemini-3.5-flash-lite`; override with a `GEMINI_MODEL` env var if that model name changes again.

## Running it

**Quick single comparison** (~1 min: DistilBERT embeddings are cached after the first run, so only the two small
heads actually retrain each time):
```bash
cd poc
python run_poc.py
```
Opens `results/report.html` in your browser automatically: the headline FFN-vs-KAN comparison, calibration, and
KAN function visualization. If `checkpoints/config.json` exists (from `experiments.py`), it reuses that config so
the headline run matches the ablation results; if `experiments/*.json` exist, it folds all three ablations into
the same report automatically.

**Full ablation suite** (layer-wise probing across all 7 DistilBERT hidden states, parameter-matched fairness
check, 5-seed statistical rigor — ~15-17 min, run once):
```bash
cd poc
python experiments.py
```
Writes raw results to `experiments/*.json`, saves head checkpoints to `checkpoints/` for the demo app, and builds
the full report itself (data → 3 ablations → checkpoints → plots → report.html, auto-opened). Run this once, then
use `run_poc.py` afterward for fast iteration (e.g. after tweaking report wording) without repeating the ~15 min
ablation sweep.

**A genuinely useful thing this ablation suite caught**: the single-seed headline run showed KAN's calibration
(ECE) beating FFN's by ~40%. Re-running both heads across 5 seeds showed that gap is *within normal run-to-run
noise* (FFN 0.0212±0.0045 vs KAN 0.0213±0.0054) — it doesn't hold up. What **does** hold up across all 5 seeds is
KAN's F1 edge (0.945±0.003 vs FFN's 0.937±0.005). The report is written to state this plainly rather than lead
with the flashier single-run number — a live example of why the multi-seed ablation exists.

**Grounded classifier** (what `app.py` actually serves by default — trains on `diverse_data.py`'s
176 hand-curated facts instead of raw HaluEval pairs, ~1 min):
```bash
cd poc
python generate_short_forms.py   # one-time: Gemini-generated short-phrase answer variants (needs GEMINI_API_KEY)
python train_diverse.py
```
Only overwrites `checkpoints/` if the post-training sanity check (12 topics never seen in training,
full-sentence + short-phrase answers) scores ≥70% on both heads — otherwise it logs a warning and leaves
the existing checkpoints alone, so a bad run can't silently break the live demo.
`generate_short_forms.py` only needs to run once; its output is cached to `data/short_forms.json`.

**Interactive demo**:
```bash
cd poc
python app.py
```
Open `http://127.0.0.1:5000`. If `checkpoints/` holds the grounded classifier (the default after running
`train_diverse.py`), paste supporting context, ask a question, and either type an answer or check
"generate" to have Gemini draft one live from that context (with an optional "make it deliberately
incorrect" toggle, to demo detection on request). If `checkpoints/` holds the original classifier (after
`experiments.py`), the UI switches to the simpler question+answer form with its disclosed length/style
caveat instead. Either way, you get both heads' hallucination probability plus a live per-prediction
explanation of which KAN edge function drove the score.

**Tests**:
```bash
cd poc
python -m pytest tests/ -v
```

**Confound check** (already run tonight, produced `experiments/length_confound.json`; rerun if you change
`data.py` or the dataset):
```bash
cd poc
python confound_check.py
```
Quantifies a real, load-bearing finding: HaluEval QA's `right_answer` is a short gold span (mean 2.2 words) while
`hallucinated_answer` is a full generated sentence (mean 11.1 words) — a raw 5x length gap that's trivially
learnable on its own (a length-only classifier gets 0.75 AUROC with zero semantic information). Roughly half the
headline run's "signal above chance" is this shortcut, not real detection ability; the defensible number, once
length is fully controlled for, is closer to AUROC 0.83-0.85. `run_poc.py` folds this into `results/report.html`
automatically as the very first thing after Setup & data. See [poc/data.py](poc/data.py)'s
`row_to_examples_length_controlled` for the control methodology -- note it does **not** by itself fix live
demo behavior (a model trained only on length-matched, very short answers generalizes badly to natural
full-sentence input); that's *why* the grounded classifier (`diverse_data.py`/`train_diverse.py`) exists
as a separate, purpose-built fix rather than reusing this control set directly. `app.py` shows the
relevant caveat automatically depending on which classifier is currently in `checkpoints/`.

## Scope: what this is and isn't

**Implemented**: hallucination detection from a frozen embedding, KAN-vs-FFN comparison, calibration analysis,
Level-1 KAN interpretability (function plots) and per-prediction explanation, layer-wise probing, a
parameter-matched fairness ablation, multi-seed statistical rigor, and a live interactive demo. Beyond the
original PoC: a hand-curated confound-free dataset, an explicit context-answer overlap feature (fixing a
real, measured limitation of frozen-embedding similarity -- true and false answers to the same question
cosine-similarity ~0.93, i.e. nearly indistinguishable), sentence-level retrieval to resist multi-fact
context confusion, short-phrase answer generalization, and live Gemini-generated answers in the demo. See
`results/report.html`'s "Follow-up" section for the full write-up.

**Deliberately not implemented (the research track beyond this PoC)**: text generation, the joint
LM-loss + hallucination-loss multi-task objective, LoRA fine-tuning of a live generative Transformer, and
cross-dataset generalization testing (TruthfulQA / Natural Questions / HotpotQA). See `results/report.html`'s
"Caveats" section for the full honest accounting of what tonight's results do and don't establish.
