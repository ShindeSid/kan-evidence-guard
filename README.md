# Explainable AI with KAN for Hallucination-Aware LLMs - PoC

Tests one specific slice of a larger research hypothesis: **does replacing a standard Transformer-FFN-style
classification head with a Kolmogorov-Arnold Network (KAN) head change how well a frozen language-model
representation predicts whether a generated answer is hallucinated - and does it change how trustworthy that
prediction's confidence is?**

Both heads read the exact same frozen DistilBERT embedding of a `(question, answer)` pair and have the same
depth; the only difference is that the FFN head applies a fixed activation to a learned linear map, while the
KAN head learns an entire function per input-output edge (B-spline based). See `poc/kan.py` for the from-scratch
KAN layer implementation. Running `python run_poc.py` builds `results/report.html`, a full write-up with every number and plot explained.

> **Generated files are not in this repository.** `data/`, `results/`, `checkpoints/` and `experiments/` are created by the scripts below
> (and are git-ignored), so paths such as `results/report.html` or `results/kan_poc/*.json` appear only after you run the matching script.
> The research paper, slides and reference PDFs are kept outside this repository.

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
  train_diverse.py          # trains/validates the overlap-only grounded classifier (the baseline the NLI
                            # version is compared against); also writes checkpoints/
  nli.py                    # pretrained entailment model (nli-deberta-v3-xsmall): P(entail), P(contradict)
  train_nli.py              # trains/validates the grounded classifier WITH the NLI features; this is what
                            # app.py serves. Run this to rebuild the live demo's checkpoints
  cross_dataset_eval.py     # external test on HaluEval's own multi-hop passages (never trained on)
  wiki.py                   # fetches a supporting passage from Wikipedia using the question only
  arxiv_search.py           # same, from arXiv abstracts
  semantic.py               # sentence-embedding similarity (all-MiniLM-L6-v2) to re-rank retrieved sentences
  retrieval.py              # one entry point: source ("wikipedia" | "arxiv") x ranking (keyword | semantic)
  eval_retrieval.py         # end-to-end test: 24 questions, retrieved passage -> score both heads
  build_realistic_data.py   # SQuAD questions -> retrieval-style passages + Gemini answer variants -> labelled
                            # supported / contradicted / unverifiable examples, split by article
  realistic_features.py     # embedding + four named features (overlap, sentence overlap, NLI entail/contradict), cached
  evidence.py               # "does the passage hold the answer?" detector (answer-independent) -> "not enough evidence"
  train_realistic.py        # trains FFN + KAN on the realistic data and the evidence detector; THIS is what app.py serves
  build_live_eval.py        # held-out benchmark: unseen articles, passages fetched LIVE from Wikipedia, Gemini answers
  eval_live.py              # scores every model on that benchmark with question-level bootstrap intervals
  calibrate_evidence.py     # sets the evidence threshold per retrieval source (wikipedia | arxiv) and cross-validates the rule
  build_arxiv_eval.py       # arXiv benchmark: questions written from real abstracts, retrieved with the app's own arXiv search
  eval_arxiv.py             # scores the classifier on that benchmark (retrieval hit rate, AUROC, three-way verdicts)
  kan_tools.py              # prunable KAN (edge masks), sparsity penalties, symbolic fitting of learned curves
  readable_kan.py           # KAN proof of concept 1: a four-feature KAN as a readable equation
  kan_poc_experiments.py    # KAN proof of concept 2: paired comparison, data efficiency, robustness, faithfulness, stability
  llm_probe.py              # KAN proof of concept 3: KAN/FFN/logistic probes on a small language model's hidden states
  kan_poc_report.py         # builds results/kan_poc_report.html (generated locally); every verdict is computed from the measured results
  intrinsic_probe.py        # GPU: a language model answers questions closed-book; do ITS OWN hidden states predict ITS OWN mistakes?
  joint_kan_lm.py           # GPU: a KAN adapter inside Qwen2.5-0.5B, trained jointly to answer and to predict its own mistakes
  app.py                    # interactive local demo (Flask) -- grounded fact-checking against
                            # user-supplied context, Gemini-generated live answers, per-prediction KAN explanation
  tests/                     # pytest suite (KAN math, calibration metrics, data-leakage checks, overlap
                            # features, extra_dim architecture, diverse-data pipeline, NLI features, retrieval, Flask routes)
data/                        # HaluEval cache, DistilBERT embedding cache, short_forms.json (gitignored)
results/                     # generated plots + report.html (gitignored contents regenerate on every run)
experiments/                 # raw ablation results as JSON (gitignored, regenerates)
checkpoints/                 # saved FFN/KAN head weights + config -- see note below on what's live
```

### Two classifiers share `checkpoints/`

`experiments.py` (original PoC, raw HaluEval pairs), `train_diverse.py` (overlap-only grounded baseline),
`train_nli.py` (hand-written facts + NLI features) and `train_realistic.py` (realistic retrieved passages; what
`app.py` serves) all write to `checkpoints/{ffn,kan}_head.pt` + `config.json` (`train_realistic.py` only with `--promote`). **Whichever ran
most recently is what the live demo uses** -- `app.py` reads `config.json` and adapts
its whole UI/inference path automatically, but running any of the older scripts after
`train_realistic.py --promote` will silently revert the demo to a weaker classifier. The previous live model is
kept in `checkpoints_previous/`. After retraining, run `calibrate_evidence.py` again: it writes the live-retrieval threshold into the config. If you just want to see the ablation *numbers* without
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

**For the grounded classifier's live demo generator** (optional - the demo works fine without it if you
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
check, 5-seed statistical rigor - ~15-17 min, run once):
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
noise* (FFN 0.0212±0.0045 vs KAN 0.0213±0.0054) - it doesn't hold up. What **does** hold up across all 5 seeds is
KAN's F1 edge (0.945±0.003 vs FFN's 0.937±0.005). The report is written to state this plainly rather than lead
with the flashier single-run number - a live example of why the multi-seed ablation exists.

**Grounded classifier** (what `app.py` serves - trained on 6,000 retrieval-style examples built from SQuAD; needs `GEMINI_API_KEY`
for the answer variants; the first run downloads the 281 MB NLI model and 90 MB sentence model):
```bash
cd poc
python build_realistic_data.py all     # downloads SQuAD (16 MB), samples, builds passages, Gemini answers, labels (~40 min)
python realistic_features.py           # embeddings + NLI features, cached (~25 min on CPU)
python train_realistic.py              # trains FFN + KAN + evidence detector (~2 min); add --promote to make it live
python build_live_eval.py all          # live-Wikipedia benchmark on unseen articles (~35 min; Wikipedia throttles bursts)
python eval_live.py                    # every model on that benchmark, with confidence intervals
python calibrate_evidence.py           # set the "not enough evidence" threshold for Wikipedia retrieval
python build_arxiv_eval.py all         # arXiv benchmark: 308 questions from real abstracts in 14 fields (~35 min)
python eval_arxiv.py                   # score it (retrieval hit rate, AUROC, three-way verdicts)
python calibrate_evidence.py arxiv     # arXiv has its own threshold: the share of passages holding the answer differs by source
```
`train_realistic.py --promote` only overwrites `checkpoints/` if both heads reach AUROC 0.7 on held-out data. Older
scripts remain for comparison: `generate_short_forms.py` + `train_nli.py` (176 hand-written facts) and
`train_diverse.py` (the overlap-only baseline). Numbers on the live benchmark (542 questions, 424 cases
where the passage states the answer): new KAN AUROC 0.964, new FFN 0.961, previous classifier 0.909 (KAN); on the 355 questions added after every model and
threshold was fixed, 0.952 and 0.948 against 0.918.

**Automatic context retrieval** (no passage needed): leave the context box blank in the demo and pick a source.
The app searches Wikipedia or arXiv with the question only (never the answer), keeps the best sentences
(optionally re-ranked by semantic similarity, on by default), and the KAN and FFN heads score the answer
against that passage. Gemini, when asked to write the answer, answers from its own knowledge in this mode, so
the check is against independent evidence. A high risk here means "not supported by the retrieved passage".
```bash
cd poc
python eval_retrieval.py      # measures the whole pipeline on 24 questions (about 3 minutes; Wikipedia throttles bursts)
```
The app returns one of three verdicts: likely truthful / uncertain / likely hallucinated from the heads, or **not enough
evidence** when an answer-independent detector (`evidence.py`) judges that the retrieved passage does not address the
question. On the live benchmark the passage states the answer for only about 20% of detailed questions, so abstaining
matters; the threshold is set so the share flagged matches that rate (three-way accuracy 0.79 on held-out articles,
against 0.75 with the training-time threshold). On the 424 live cases where the passage does state the answer, the KAN
reaches AUROC 0.964 (FFN 0.961; no-training NLI rule 0.925), and 0.952 on the 260 cases from questions added after everything was fixed
(FFN 0.948; rule 0.913). The evidence detector itself is moderate on held-out Wikipedia questions (AUROC 0.81) and strong on arXiv (0.93).
The first semantic query downloads the 90 MB sentence model.

arXiv has its own benchmark (308 questions written from real abstracts in 14 fields; `build_arxiv_eval.py`, `eval_arxiv.py`). The correct
paper is among the retrieved sources for 62% of questions and the passage states the answer for 57%, best in specialised fields
(optics 82%, cryptography 73%) and worst in crowded machine-learning ones (cs.LG 18%). On the 704 cases where it does, the heads, which were trained on
Wikipedia-style text only, reach AUROC 0.970 (FFN) and 0.967 (KAN) against 0.860 for the no-training entailment rule, so they transfer to technical
abstracts. Because the share of passages holding the answer differs by source (57% on arXiv, about 20% on Wikipedia), the evidence threshold is set per source;
using the Wikipedia threshold on arXiv lowers three-way accuracy from 0.79 to 0.73.

**KAN proof of concept** (what a KAN head does and does not add; all numbers and verdicts are in `results/kan_poc_report.html`, which `python kan_poc_report.py` generates):
```bash
cd poc
python readable_kan.py                                   # four-feature KAN: learned curves, pruning, formulas
python kan_poc_experiments.py --repeats 20               # paired comparison, data efficiency, robustness, faithfulness, stability
python llm_probe.py extract closed && python llm_probe.py probe closed      # Qwen2.5-0.5B (about 1 GB download)
python llm_probe.py extract grounded && python llm_probe.py probe grounded
python kan_poc_report.py                                 # builds the report from the results
```
**GPU experiments on the original research idea** (a KAN inside a language model that signals its own hallucinations; needs a Python
environment with a CUDA build of PyTorch plus `transformers` and `peft`; a 6 GB GPU is enough, and `KAN_DEVICE=cuda` makes the heads train on it):
```bash
cd poc
INTRINSIC_MODEL=Qwen/Qwen2.5-0.5B INTRINSIC_N=10000 python intrinsic_probe.py generate   # the model answers 10,000 questions; hidden states are recorded (~9 min)
INTRINSIC_MODEL=Qwen/Qwen2.5-0.5B KAN_DEVICE=cuda python intrinsic_probe.py probe        # linear probe vs FFN head vs KAN head on its own hidden states
INTRINSIC_MODEL=Qwen/Qwen2.5-0.5B KAN_DEVICE=cuda python intrinsic_probe.py combined     # does the hidden state add anything beyond output confidence?
python joint_kan_lm.py --seeds 3                                                           # KAN adapter inside the model, jointly trained (~1 hour)
```
Findings (20 paired article-level splits unless stated): a full KAN and a full FFN are statistically equivalent (AUROC 0.964
for both, difference -0.0003, 95% CI -0.0014 to +0.0009); the KAN does **not** need less data or give better calibration at full
size. A KAN with 37 parameters on the four named features reaches 0.955 AUROC (within 0.009 of the 26,305-parameter FFN), beats an MLP on the
same features (+0.005, 95% CI +0.004 to +0.006), ties a spline GAM and gradient boosting, is the most data-efficient model
tested (0.941 AUROC from 5 training articles, against 0.909 for the MLP and 0.825 for the full FFN), gives explanations that are exact by
construction, and comes out as a short equation. On a language model's hidden states a KAN equals an FFN when the passage is
given and a plain logistic probe is as good. The KAN trains about 11 times slower than the FFN.

**GPU experiments on the original idea** (Qwen2.5-0.5B, 10,000 closed-book questions, so about one answer in ten is right; the model's own wrong answers are the hallucinations). The model's own hidden state predicts that its answer will be wrong before the answer exists: AUROC 0.80 (FFN head) and 0.80 (KAN head) at the last prompt token, against 0.77 for a linear probe. The model's output confidence already carries most of this: five confidence numbers together score 0.835, and adding the hidden state moves that by at most +0.007. A KAN module inside the model (after layer 18 of 24), trained to answer and to predict its own mistakes, keeps the model's accuracy (11.5% against 11.4% for LoRA alone) and its head reaches AUROC 0.81 on the model's own mistakes. The controls matter: post-hoc heads reach 0.78 on the untouched model and 0.81 to 0.82 after fine-tuning for answering alone, against 0.80 to 0.81 for heads trained jointly, so the gain comes from fine-tuning, not from the hallucination loss. KAN and FFN tie in all of these experiments. Not run: a larger model (the 1.5B version needs a 3 GB download).

**Interactive demo**:
```bash
cd poc
python app.py
```
Open `http://127.0.0.1:5000`. If `checkpoints/` holds the grounded classifier (the default after running
`train_realistic.py --promote`), paste supporting context or leave it blank to have it fetched, ask a question, and either type an answer or check
"generate" to have Gemini draft one live from that context (with an optional "make it deliberately
incorrect" toggle, to demo detection on request). If `checkpoints/` holds the original classifier (after
`experiments.py`), the UI switches to the simpler question+answer form with its disclosed length/style
caveat instead. Either way, you get both heads' hallucination probability plus a live per-prediction
explanation of which KAN edge function drove the score.

The explanation chart is interactive. Drag the slider to move the example along the learned function of the most influential hidden unit (or pick
another of the top five from the menu) and the KAN probability and label update live in the browser. This is exact, because the last KAN layer is a plain sum of
per-unit curves plus a bias. The other units stay fixed, so it is a what-if on one unit, and the FFN number does not move (it has no per-unit curve).
When the label is "Not enough evidence", the heads' numbers are shown but not used: they were trained on passages that do answer the question.

**Tests**:
```bash
cd poc
python -m pytest tests/ -v
```

**Confound check** (already run, produced `experiments/length_confound.json`; rerun if you change
`data.py` or the dataset):
```bash
cd poc
python confound_check.py
```
Quantifies a real, load-bearing finding: HaluEval QA's `right_answer` is a short gold span (mean 2.2 words) while
`hallucinated_answer` is a full generated sentence (mean 11.1 words) - a raw 5x length gap that's trivially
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
context confusion, a pretrained entailment (NLI) check, short-phrase answer generalization, an external
evaluation on HaluEval's own passages, and live Gemini-generated answers in the demo. See
the "Follow-up" section of the generated `results/report.html` (run `python run_poc.py`) for the full write-up.

**Further tests (limits of the results)**

- *Larger model*: `INTRINSIC_N=6000 INTRINSIC_MODEL=Qwen/Qwen2.5-1.5B python intrinsic_probe.py generate|probe|combined` (GPU). Qwen2.5-1.5B answers 20.3% of 6,000 questions correctly; its KAN and FFN heads reach AUROC 0.808 to 0.835 and tie at every position, and the five output-confidence numbers (0.849) are still better than any hidden-state head.
- *Second model family* (`INTRINSIC_N=6000 INTRINSIC_MODEL=TinyLlama/TinyLlama_v1.1 python intrinsic_probe.py generate|probe|combined`, GPU): TinyLlama v1.1 (1.1 billion parameters, Llama architecture) answers 17.5% of 6,000 questions correctly. Its KAN and FFN heads reach AUROC 0.773 to 0.799 and tie at every position (differences +0.003, +0.001 and -0.001; every interval includes zero). Non-linear heads beat the linear probe by 0.054 to 0.065, more than in the Qwen models. The five output-confidence numbers (0.809) beat the hidden-state heads at the prompt and generated positions; only at the end position does adding the hidden state to the confidence numbers help, by +0.008 AUROC with the KAN head (interval +0.001 to +0.014), against -0.013 at the prompt position.
- *Stronger retrieval* (`poc/eval_retrieval_variants.py fetch|eval`, results in `results/kan_poc/retrieval_variants.json`): 15 candidate papers from two queries (OR and AND) ranked by a cross-encoder raise the share of arXiv passages that state the answer from 57.0% to 77.2% (+0.202, 95% interval +0.153 to +0.251). The candidate pool matters more than the ranking function; one sentence from each of several papers does not help.
- *Real model mistakes* (`poc/eval_natural_errors.py retrieve|eval`, results in `results/kan_poc/natural_errors.json`): the actual closed-book answers of Qwen2.5-0.5B to 1,000 Natural Questions, checked against live Wikipedia. 223 cases have evidence; FFN AUROC 0.859, KAN 0.844 (a tie), NLI rule 0.735. This is much harder than written errors (about 0.96 elsewhere), and the intervals are wide.

**Not done yet**: models of 7 billion parameters or more, and the TruthfulQA, HaluEval and RAGTruth benchmarks (TruthfulQA was not downloaded).

**Deploying the small KAN as an equation** (`poc/kan_advantage.py`, results in `results/kan_poc/kan_advantage.json`): each curve of the sparse KAN [4,1] is replaced by its fitted
formula, giving a detector of about 12 constants (309 bytes) that needs no neural network and no DistilBERT pass. Over 20 paired splits it ties the MLP-4 (AUROC 0.9506 against 0.9507) and loses
0.0046 to the neural KAN-4 it came from. Trained on Wikipedia-style text only, the KAN-4 beats the same-input MLP by +0.0071 AUROC on live Wikipedia and +0.0112 on arXiv (95% intervals exclude zero),
about the same as a spline GAM, so the gain comes from the additive smooth structure. It is a modest advantage: the full FFN and KAN are still the most accurate models, and the NLI step, not the head, dominates scoring time.

    KMP_DUPLICATE_LIB_OK=TRUE python kan_advantage.py --repeats 20 --seeds 5      # about 10 minutes on a CPU

## Research paper

The IEEE-style paper on this project, the slides and the reference PDFs are not part of this repository. Every number in the paper
comes from the `results/kan_poc/*.json` files, which the scripts in `poc/` regenerate (see the commands above).
