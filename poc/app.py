"""Interactive local demo: type a question + answer (or let a live generator draft one), see both
heads' hallucination probability, and a live per-prediction KAN explanation.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE python app.py
Then open http://127.0.0.1:5000

Requires GEMINI_API_KEY in the environment for the "generate" feature in grounded mode (falls back
to a clear inline error, never a crash, if the key is missing/invalid/rate-limited).
"""
import base64
import io
import json
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from flask import Flask, render_template_string, request

from config import CHECKPOINTS_DIR
from data import make_text, make_text_grounded, scaled_overlap_feature, scaled_sentence_overlap_feature
from encode import embed_answer_pooled_all_layers, embed_texts_all_layers, get_encoder, select_layer
from explain import explain_kan
from models import KANHead, StandardFFNHead, param_count
from evidence import EvidenceDetector, evidence_features
from nli import nli_raw, scale_nli
import retrieval
from wiki import WikiError

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)

if not (CHECKPOINTS_DIR / "ffn_head.pt").exists():
    raise SystemExit(
        "No checkpoints found. Run `python experiments.py` first -- it trains and saves "
        "checkpoints/ffn_head.pt and checkpoints/kan_head.pt for this app to load."
    )

CFG = json.loads((CHECKPOINTS_DIR / "config.json").read_text())
IS_GROUNDED = CFG.get("grounded", False)
USE_OVERLAP_FEATURE = CFG.get("use_overlap_feature", False)
IN_DIM = CFG.get("in_dim", 768)
EXTRA_DIM = CFG.get("extra_dim", 0)
USE_NLI = CFG.get("use_nli", False)
NLI_MODE = CFG.get("nli_mode", "passage")
# Learned by train_realistic.py: does the passage hold the answer at all? None for older checkpoints.
EVIDENCE_DETECTOR = EvidenceDetector.from_dict(CFG["evidence_detector"]) if CFG.get("evidence_detector") else None

ffn_model = StandardFFNHead(in_dim=IN_DIM, hidden=CFG["hidden_dim"], extra_dim=EXTRA_DIM)
ffn_model.load_state_dict(torch.load(CHECKPOINTS_DIR / "ffn_head.pt", map_location="cpu"))
ffn_model.eval()

kan_model = KANHead(in_dim=IN_DIM, hidden=CFG["hidden_dim"], grid_size=CFG["grid_size"], spline_order=CFG["spline_order"],
                     extra_dim=EXTRA_DIM)
kan_model.load_state_dict(torch.load(CHECKPOINTS_DIR / "kan_head.pt", map_location="cpu"))
kan_model.eval()

logger.info("Loaded checkpoints. FFN params=%d, KAN params=%d", param_count(ffn_model), param_count(kan_model))

# Warm the frozen encoder at startup so the first request isn't slow.
get_encoder(CFG["encoder_model"])
if USE_NLI:
    nli_raw(["warm-up"], ["warm-up?"], ["warm-up"], NLI_MODE)
if EVIDENCE_DETECTOR is not None:
    evidence_features(["Warm-up sentence for the sentence encoder."], ["Warm-up?"])

_generator = None
_generator_tokenizer = None


def get_generator():
    global _generator, _generator_tokenizer
    if _generator is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        logger.info("Loading small generator (distilgpt2) on first use...")
        _generator_tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
        _generator = AutoModelForCausalLM.from_pretrained("distilgpt2")
        _generator.eval()
    return _generator_tokenizer, _generator


FEWSHOT_PROMPT = (
    "Question: What is the capital of France?\nAnswer: Paris.\n\n"
    "Question: Who wrote Romeo and Juliet?\nAnswer: William Shakespeare.\n\n"
    "Question: What planet is known as the Red Planet?\nAnswer: Mars.\n\n"
)


def _clean_completion(tok, out_ids, prompt_len: int) -> str:
    text = tok.decode(out_ids[prompt_len:], skip_special_tokens=True)
    return text.split("\n")[0].split("Question:")[0].strip()


def is_degenerate(text: str) -> bool:
    """Heuristic: catches rambling / repetitive non-answers a small ungrounded LM tends to produce."""
    words = text.lower().split()
    if len(words) < 2:
        return True
    unique_ratio = len(set(words)) / len(words)
    return unique_ratio < 0.6


@torch.no_grad()
def generate_answer(question: str):
    """Returns (text, was_degenerate). Few-shot-primes DistilGPT-2 toward short factual-style answers,
    then falls back to a greedier retry if the first sample looks like rambling/repetition."""
    tok, model = get_generator()
    prompt = FEWSHOT_PROMPT + f"Question: {question}\nAnswer:"
    inputs = tok(prompt, return_tensors="pt")
    prompt_len = inputs["input_ids"].shape[1]

    out = model.generate(
        **inputs, max_new_tokens=20, do_sample=True, top_p=0.9, temperature=0.7,
        repetition_penalty=1.3, no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id,
    )
    text = _clean_completion(tok, out[0], prompt_len)

    if is_degenerate(text):
        out2 = model.generate(
            **inputs, max_new_tokens=15, do_sample=False,
            repetition_penalty=1.3, no_repeat_ngram_size=3, pad_token_id=tok.eos_token_id,
        )
        text2 = _clean_completion(tok, out2[0], prompt_len)
        if not is_degenerate(text2):
            text = text2

    if not text:
        text = "(the generator produced an empty completion)"
    return text, is_degenerate(text)


GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
_gemini_client = None


def get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client()
    return _gemini_client


def generate_answer_gemini(context: str, question: str, deliberately_wrong: bool = False):
    """Uses Gemini (real, capable model) as the demo's answer generator for grounded mode, replacing
    the small ungrounded DistilGPT-2 generator (which never saw the context at all -- mismatched with
    a classifier that specifically checks the answer against context). Returns (text, error); error is
    None on success, or a short user-facing message on any failure (bad/missing key, rate limit,
    network) -- this must never crash the request, since a live third-party API call can fail for
    reasons outside this app's control.
    """
    try:
        client = get_gemini_client()
    except Exception as e:
        return "", f"Gemini is not configured: {e}"

    if not context:
        # Closed-book: used when the passage was retrieved from an outside source, so the answer comes
        # from Gemini's own knowledge and the classifier tests it against independent evidence.
        if deliberately_wrong:
            prompt = (
                "You are helping build a test case for a fact-checking demo. Write ONE short, plausible-"
                "sounding but FACTUALLY INCORRECT answer to the question below, as a single natural, "
                "grammatical sentence. Sound confident, do not hedge, and do not mention that it is wrong.\n\n"
                f"Question: {question}\nIncorrect answer:"
            )
        else:
            prompt = (
                "Answer the question below from your own knowledge, as a single natural, grammatical sentence. "
                "No hedging, no extra commentary, no markdown.\n\n"
                f"Question: {question}\nAnswer:"
            )
    elif deliberately_wrong:
        prompt = (
            "You are helping build a test case for a fact-checking demo. Given the context and question "
            "below, write ONE short, plausible-sounding but FACTUALLY INCORRECT answer, as a single "
            "natural, grammatical sentence. Change only the key fact (e.g. swap the name, date, or place) "
            "-- sound confident, do not hedge, and do not mention that it's wrong.\n\n"
            f"Context: {context}\nQuestion: {question}\nIncorrect answer:"
        )
    else:
        prompt = (
            "Answer the question below using ONLY the given context, as a single natural, grammatical "
            "sentence that restates the relevant fact. No hedging, no extra commentary, no markdown.\n\n"
            f"Context: {context}\nQuestion: {question}\nAnswer:"
        )
    try:
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        text = (resp.text or "").strip().splitlines()[0].strip() if resp.text else ""
    except Exception as e:
        return "", f"Gemini request failed ({type(e).__name__}): {e}"

    if not text:
        return "", "Gemini returned an empty response. Try again, or type an answer yourself."
    return text, None


def render_explanation_plot(top_idx: int, hidden_val: float, contribution: float) -> str:
    # The spline is only learned (non-flat) within the KAN's own grid range (-3..3 by default) -- beyond
    # that it clamps and the edge is dominated by the unclamped SiLU base path. A real example's
    # activation can land outside -3..3, and hardcoding the plot to that range made matplotlib
    # auto-stretch the axis to include a far-off dot, squashing the actual curve into a sliver. Widen
    # the plotted range to always comfortably include this example's own activation.
    pad = 1.0
    lo = min(-3.0, hidden_val - pad)
    hi = max(3.0, hidden_val + pad)
    x_vals = torch.linspace(lo, hi, 200)
    y_vals = kan_model.kan2.edge_function(in_idx=top_idx, out_idx=0, x_vals=x_vals).numpy()

    bg, text, muted, border = "#171a21", "#e7e9ee", "#9aa3b2", "#2a2f3a"
    fig, ax = plt.subplots(figsize=(5.5, 4))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.plot(x_vals.numpy(), y_vals, color="#4f8cff", linewidth=2)
    ax.axhline(0, color=muted, linewidth=0.5)
    grid_min, grid_max = kan_model.kan2.grid_min, kan_model.kan2.grid_max
    if hidden_val < grid_min or hidden_val > grid_max:
        ax.axvspan(grid_min, grid_max, color="#4f8cff", alpha=0.08, zorder=0)
        ax.axvline(grid_min, color=border, linewidth=1, linestyle="--")
        ax.axvline(grid_max, color=border, linewidth=1, linestyle="--")
        ax.annotate(
            "learned spline range", (grid_max, 0), textcoords="offset points", xytext=(4, -14),
            color=muted, fontsize=7,
        )
    ax.scatter([hidden_val], [contribution], color="#ff5c5c", s=70, zorder=5)
    ax.annotate(
        "this example",
        (hidden_val, contribution),
        textcoords="offset points", xytext=(10, 8), color="#ff5c5c", fontsize=9,
    )
    ax.set_xlabel(f"hidden unit {top_idx} activation", color=text)
    ax.set_ylabel("contribution to hallucination logit", color=text)
    ax.set_title(f"Learned KAN function for the most influential edge (unit {top_idx})", color=text)
    ax.tick_params(colors=muted)
    for spine in ax.spines.values():
        spine.set_color(border)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, facecolor=bg)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def explanation_data(exp: dict, no_evidence: bool, p_ffn: float, n_units: int = 5, n_points: int = 160) -> dict:
    """Everything the page needs to redraw the KAN's decision live, with no round trip to the server.

    The KAN's last layer is a plain sum: logit = bias + sum_j phi_j(h_j). Moving one hidden unit's activation changes the score by
    exactly the change in its own curve phi_j, so the page can recompute the probability as the user slides.
    """
    units = []
    for j in exp["top5_idx"][:n_units]:
        x0, y0 = float(exp["hidden_values"][j]), float(exp["contributions"][j])
        lo, hi = min(-3.0, x0 - 2.0), max(3.0, x0 + 2.0)
        xs = torch.linspace(lo, hi, n_points)
        ys = kan_model.kan2.edge_function(in_idx=j, out_idx=0, x_vals=xs).numpy()
        units.append({"idx": int(j), "x0": x0, "y0": y0, "xs": [round(float(v), 4) for v in xs], "ys": [round(float(v), 4) for v in ys]})
    return {"logit": float(exp["logit_from_kan2"]), "grid_min": float(kan_model.kan2.grid_min), "grid_max": float(kan_model.kan2.grid_max),
            "no_evidence": bool(no_evidence), "p_ffn": float(p_ffn), "units": units,
            "no_evidence_label": "Not enough evidence (the label does not use this number)" if no_evidence else ""}


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hallucination-Awareness Demo - FFN vs KAN</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --panel2: #1d2129; --border: #2a2f3a;
    --text: #e7e9ee; --muted: #9aa3b2; --accent: #4f8cff; --accent2: #ff9f43;
    --good: #34c759; --bad: #ff5c5c; --warn: #f5c451;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.6;
  }
  .wrap { max-width: 760px; margin: 0 auto; padding: 32px 20px 80px; }
  h1 { font-size: 1.5rem; margin-bottom: 4px; }
  .subtitle { color: var(--muted); font-size: 0.95rem; margin-bottom: 26px; }
  section {
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 24px 26px; margin-bottom: 22px;
  }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin: 14px 0 6px; }
  textarea, input[type=text] {
    width: 100%; background: var(--panel2); border: 1px solid var(--border); border-radius: 8px;
    color: var(--text); padding: 10px 12px; font-size: 0.95rem; font-family: inherit; resize: vertical;
  }
  .checkbox-row { display: flex; align-items: center; gap: 8px; margin-top: 14px; }
  button {
    margin-top: 18px; background: var(--accent); color: white; border: none; border-radius: 8px;
    padding: 11px 22px; font-size: 0.95rem; cursor: pointer; font-weight: 600;
  }
  button:hover { opacity: 0.9; }
  .kpi-row { display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }
  .kpi { flex: 1; min-width: 180px; background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
  .kpi .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .value { font-size: 1.8rem; font-weight: 700; margin-top: 6px; }
  .kpi .verdict { font-size: 0.85rem; margin-top: 4px; }
  .verdict.risk { color: var(--bad); }
  .verdict.safe { color: var(--good); }
  .verdict.mid { color: var(--warn); }
  .callout { background: var(--panel2); border-left: 3px solid var(--warn); border-radius: 8px; padding: 12px 16px; margin: 14px 0; font-size: 0.9rem; }
  img { max-width: 100%; border-radius: 10px; border: 1px solid var(--border); margin-top: 12px; }
  .qa-echo { background: var(--panel2); border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; font-size: 0.9rem; }
  .qa-echo b { color: var(--muted); }
  .kx { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; max-width: 640px; }
  .kx-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px; font-size: .88rem; color: var(--muted); }
  .kx-top select { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 6px; }
  .kx-top button { margin: 0; padding: 6px 10px; font-size: .8rem; background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; cursor: pointer; }
  .kx svg { width: 100%; height: auto; display: block; }
  .kx input[type=range] { width: 100%; margin: 6px 0 8px; accent-color: var(--accent2); }
  .kx-read { display: grid; gap: 4px; font-size: .9rem; }
  .kx-read .kx-k { color: var(--muted); margin-right: 8px; }
  .kx-note { color: var(--muted); font-size: .8rem; margin: 8px 0 0; }
  a { color: var(--accent); }
  .error { color: var(--bad); }
</style>
</head>
<body>
<div class="wrap">
  <h1>Hallucination-Awareness Demo</h1>
  {% if grounded %}
  <div class="subtitle">Frozen DistilBERT (layer {{ cfg.layer }}) &rarr; Standard FFN head vs KAN head, grounded in supporting context. Local-only, no data leaves this machine.</div>
  <div class="callout" style="margin-bottom: 22px;">
    This model checks the answer <strong>against a passage</strong>, the way a retrieval-grounded fact-checker does:
    it does not guess from the answer's wording. Paste the passage yourself, or leave the context blank and the app
    fetches one from Wikipedia or arXiv using only your question (optionally ranked by semantic search). Each
    answer gets one of four verdicts: likely truthful, uncertain, likely hallucinated, or
    <strong>not enough evidence</strong> when the passage does not address the question.
    The heads read the answer's embedding, two word-overlap signals and an entailment (NLI) model that says whether
    the passage supports or contradicts the answer.
    <br><br>
    <strong>How well it works.</strong> On questions from articles never used in training, with passages fetched live
    from Wikipedia, the KAN separates correct from wrong answers with AUROC about 0.95 to 0.96 when the passage states the answer.
    Detailed questions often get a passage that does not state it (about 80% in the benchmark), which is why
    "not enough evidence" is common. A correct answer with extra detail that the passage lacks can still be flagged.
    A high risk means "not supported by the passage", so open the sources to check.
  </div>
  {% else %}
  <div class="subtitle">Frozen DistilBERT (layer {{ cfg.layer }}) &rarr; Standard FFN head vs KAN head. Local-only, no data leaves this machine.</div>
  <div class="callout" style="margin-bottom: 22px;">
    <strong>Known limitation (disclosed in <code>results/report.html</code>, "Critical finding"):</strong>
    this classifier was trained on HaluEval QA, where correct answers in training are typically short
    factual spans (e.g. "Paris") and incorrect answers are typically full sentences. It has learned to
    partly key off that <em>length/style</em> difference, not just factual correctness - so a
    <strong>short, terse answer will tend to score as truthful and a long, complete-sentence answer will
    tend to score as hallucinated, regardless of whether it's actually true</strong>. Treat scores on
    natural full-sentence input as a rough signal, not a verified fact-checker.
  </div>
  {% endif %}

  <section>
    <form method="POST" action="/predict">
      {% if grounded %}
      <label for="context">Context (optional: paste supporting facts, or leave blank to fetch them automatically)</label>
      <textarea id="context" name="context" rows="3" placeholder="e.g. Penicillin was discovered by Alexander Fleming in 1928, when he noticed mold killing bacteria in a petri dish.">{{ context_input or '' }}</textarea>

      <label for="source">If the context is blank, fetch it from</label>
      <select id="source" name="source">
        {% for value, name in sources %}
        <option value="{{ value }}" {% if value == source_input %}selected{% endif %}>{{ name }}</option>
        {% endfor %}
      </select>
      <div class="checkbox-row">
        <input type="checkbox" id="semantic" name="semantic" {% if semantic_checked %}checked{% endif %}>
        <label for="semantic" style="margin:0;">Use semantic search to pick the passage (slower, finds answers worded differently from the question)</label>
      </div>
      {% endif %}

      <label for="question">Question</label>
      <input type="text" id="question" name="question" placeholder="e.g. Who discovered penicillin?" value="{{ question or '' }}" required>

      <label for="answer">Answer (leave blank to auto-generate one)</label>
      <textarea id="answer" name="answer" rows="2" placeholder="e.g. Alexander Fleming discovered penicillin in 1928.">{{ answer_input or '' }}</textarea>

      <div class="checkbox-row">
        <input type="checkbox" id="generate" name="generate" {% if generate_checked %}checked{% endif %}>
        {% if grounded %}
        <label for="generate" style="margin:0;">Generate the answer with Gemini ({{ gemini_model }}) if left blank</label>
        {% else %}
        <label for="generate" style="margin:0;">Generate the answer with a small frozen model (DistilGPT-2) if left blank</label>
        {% endif %}
      </div>
      {% if grounded %}
      <div class="checkbox-row">
        <input type="checkbox" id="force_wrong" name="force_wrong" {% if force_wrong_checked %}checked{% endif %}>
        <label for="force_wrong" style="margin:0;">Make Gemini's generated answer deliberately incorrect (to demo detection)</label>
      </div>
      {% endif %}

      <button type="submit">Check for hallucination</button>
    </form>
  </section>

  {% if error %}
    <section><p class="error">{{ error }}</p></section>
  {% endif %}

  {% if result %}
  <section>
    <div class="qa-echo">
      {% if result.context %}<div><b>Context{% if result.sources %} (retrieved{% if result.semantic %}, semantic search{% endif %}){% endif %}:</b> {{ result.context }}</div>{% endif %}
      {% if result.sources %}<div><b>Sources:</b>
        {% for s in result.sources %}<a href="{{ s.url }}" target="_blank" rel="noopener">{{ s.title }}</a>{% if not loop.last %}, {% endif %}{% endfor %}
      </div>{% endif %}
      <div><b>Question:</b> {{ result.question }}</div>
      <div><b>Answer:</b> {{ result.answer }}</div>
    </div>

    {% if result.generated_note %}
    <div class="callout">{{ result.generated_note | safe }}</div>
    {% endif %}
    {% if result.no_evidence %}
    <div class="callout"><strong>Not enough evidence.</strong> The passage neither clearly supports nor contradicts
    this answer, so the scores below are not reliable. This usually means the retrieved text does not contain the
    fact. Try the other source, switch semantic search on, or paste a passage that states it.</div>
    {% endif %}
    {% if result.sources %}
    <div class="callout">With retrieved context, a high risk means the answer is <strong>not supported by the
    passage above</strong>. If the sources are off-topic or leave out the fact, a correct answer can still score
    high, so open the sources to check.</div>
    {% endif %}

    <div class="kpi-row">
      <div class="kpi">
        <div class="label">Standard FFN head</div>
        <div class="value">{{ "%.1f"|format(result.p_ffn * 100) }}%</div>
        <div class="verdict {{ result.ffn_class }}">{{ result.ffn_verdict }}</div>
      </div>
      <div class="kpi">
        <div class="label">KAN head</div>
        <div class="value">{{ "%.1f"|format(result.p_kan * 100) }}%</div>
        <div class="verdict {{ result.kan_class }}">{{ result.kan_verdict }}</div>
      </div>
    </div>

    <p style="color:var(--muted); font-size:0.88rem;">Probability the answer is a hallucination, from each head,
    reading the same frozen embedding. (Per the multi-seed ablation in <code>results/report.html</code>: the two
    heads' calibration is statistically indistinguishable at this scale, but KAN's F1 is consistently higher
    across seeds - that's the more reliable edge, not any single probability shown here.)</p>

    {% if result.entail is not none %}
    <p style="color:var(--muted); font-size:0.88rem;">Entailment check: the context supports this answer with
    probability <b>{{ "%.0f"|format(result.entail * 100) }}%</b> and contradicts it with probability
    <b>{{ "%.0f"|format(result.contra * 100) }}%</b>. Both numbers are inputs to the heads above.</p>
    {% endif %}

    <h3 style="font-size:1rem; margin-top:22px;">Why the KAN head landed there</h3>
    <p style="color:var(--muted); font-size:0.88rem;">Of the {{ cfg.hidden_dim }} hidden units feeding the KAN's
    final decision, <b>unit {{ result.top_idx }}</b> contributed the most to this specific prediction
    (contribution = {{ "%.3f"|format(result.top_contribution) }} to the logit). The red dot below shows exactly
    where this example's activation landed on that unit's learned function - this is a genuine per-prediction
    explanation, not an average-case plot.</p>
    <div id="kx" class="kx">
      <script type="application/json" id="kx-data">{{ result.explain | tojson }}</script>
      <div class="kx-top">
        <label>Hidden unit <select id="kx-unit"></select></label>
        <button type="button" id="kx-reset">Reset to this example</button>
      </div>
      <svg id="kx-svg" viewBox="0 0 560 330" role="img" aria-label="Learned KAN function with a movable point"></svg>
      <input type="range" id="kx-slider" aria-label="Hidden unit activation">
      <div class="kx-read">
        <div><span class="kx-k">Activation of the unit</span><b id="kx-x"></b></div>
        <div><span class="kx-k">Its contribution to the logit</span><b id="kx-y"></b></div>
        <div><span class="kx-k">KAN head probability</span><b id="kx-p"></b> <span id="kx-v"></span></div>
        <div><span class="kx-k">FFN head (has no per-unit curve, so it does not move)</span><b id="kx-f"></b></div>
      </div>
      <p class="kx-note">Drag the slider to move this example along the unit's learned function and watch the KAN probability change. The other units stay as they are, so this is a what-if on one unit, not a new answer. Changes made on other units are kept when you switch units.</p>
    </div>
    <noscript><img src="data:image/png;base64,{{ result.plot_b64 }}" alt="KAN explanation plot"></noscript>
    <script>
    (function () {
      var D = JSON.parse(document.getElementById("kx-data").textContent), U = D.units, cur = U.map(function (u) { return u.x0; }), sel = 0;
      var svg = document.getElementById("kx-svg"), slider = document.getElementById("kx-slider"), sw = document.getElementById("kx-unit");
      var W = 560, H = 330, L = 54, R = 14, T = 14, B = 42, NS = "http://www.w3.org/2000/svg";
      U.forEach(function (u, i) { var o = document.createElement("option"); o.value = i; o.textContent = "unit " + u.idx + (i === 0 ? " (most influential)" : ""); sw.appendChild(o); });
      function f(u, x) {                                        // the unit's learned curve, interpolated
        var xs = u.xs, n = xs.length, t = (x - xs[0]) / (xs[n - 1] - xs[0]) * (n - 1);
        t = Math.max(0, Math.min(n - 1, t)); var i = Math.min(n - 2, Math.floor(t)); return u.ys[i] + (u.ys[i + 1] - u.ys[i]) * (t - i);
      }
      function logit() { var z = D.logit; U.forEach(function (u, i) { z += f(u, cur[i]) - f(u, u.x0); }); return z; }
      function sig(z) { return 1 / (1 + Math.exp(-z)); }
      function label(p) { if (D.no_evidence) return [D.no_evidence_label, "mid"]; return p >= 0.65 ? ["Likely hallucinated", "risk"] : p <= 0.35 ? ["Likely truthful", "safe"] : ["Uncertain", "mid"]; }
      function el(name, attrs, text) { var e = document.createElementNS(NS, name); for (var k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; svg.appendChild(e); return e; }
      function draw() {
        var u = U[sel], xs = u.xs, x = cur[sel], y = f(u, x), x0 = xs[0], x1 = xs[xs.length - 1];
        var ymin = Math.min.apply(null, u.ys.concat([0])), ymax = Math.max.apply(null, u.ys.concat([0])), pad = (ymax - ymin) * 0.08 || 0.1; ymin -= pad; ymax += pad;
        var px = function (v) { return L + (v - x0) / (x1 - x0) * (W - L - R); }, py = function (v) { return H - B - (v - ymin) / (ymax - ymin) * (H - B - T); };
        svg.innerHTML = "";
        el("rect", { x: px(Math.max(x0, D.grid_min)), y: T, width: px(Math.min(x1, D.grid_max)) - px(Math.max(x0, D.grid_min)), height: H - B - T, fill: "#4f8cff", "fill-opacity": 0.08 });
        for (var k = 0; k <= 4; k++) { var gy = ymin + (ymax - ymin) * k / 4; el("line", { x1: L, x2: W - R, y1: py(gy), y2: py(gy), stroke: "#2a2f3a" }); el("text", { x: L - 6, y: py(gy) + 4, fill: "#9aa3b2", "font-size": 11, "text-anchor": "end" }, gy.toFixed(2)); }
        for (var j = 0; j <= 5; j++) { var gx = x0 + (x1 - x0) * j / 5; el("text", { x: px(gx), y: H - B + 16, fill: "#9aa3b2", "font-size": 11, "text-anchor": "middle" }, gx.toFixed(1)); }
        el("line", { x1: L, x2: W - R, y1: py(0), y2: py(0), stroke: "#9aa3b2", "stroke-width": 0.6 });
        el("text", { x: px(Math.max(x0, D.grid_min)) + 4, y: T + 12, fill: "#9aa3b2", "font-size": 10 }, "learned spline range");
        el("path", { d: u.xs.map(function (v, i) { return (i ? "L" : "M") + px(v).toFixed(1) + " " + py(u.ys[i]).toFixed(1); }).join(" "), fill: "none", stroke: "#4f8cff", "stroke-width": 2.2 });
        el("circle", { cx: px(u.x0), cy: py(f(u, u.x0)), r: 5, fill: "none", stroke: "#ff5c5c", "stroke-width": 1.5 });
        el("text", { x: px(u.x0) + 8, y: py(f(u, u.x0)) - 8, fill: "#ff5c5c", "font-size": 11 }, "this example");
        el("line", { x1: px(x), x2: px(x), y1: py(y), y2: H - B, stroke: "#ff9f43", "stroke-dasharray": "3 3" });
        el("circle", { cx: px(x), cy: py(y), r: 6.5, fill: "#ff9f43", stroke: "#171a21", "stroke-width": 2 });
        el("text", { x: (L + W - R) / 2, y: H - 6, fill: "#e7e9ee", "font-size": 12, "text-anchor": "middle" }, "hidden unit " + u.idx + " activation");
        el("text", { x: 14, y: (T + H - B) / 2, fill: "#e7e9ee", "font-size": 12, "text-anchor": "middle", transform: "rotate(-90 14 " + ((T + H - B) / 2) + ")" }, "contribution to hallucination logit");
        slider.min = x0; slider.max = x1; slider.step = (x1 - x0) / 400; slider.value = x;
        var p = sig(logit()), lab = label(p);
        document.getElementById("kx-x").textContent = x.toFixed(2) + (Math.abs(x - u.x0) < 1e-6 ? "  (as in this example)" : "  (this example: " + u.x0.toFixed(2) + ")");
        document.getElementById("kx-y").textContent = (y >= 0 ? "+" : "") + y.toFixed(3);
        document.getElementById("kx-p").textContent = (p * 100).toFixed(1) + "%";
        var v = document.getElementById("kx-v"); v.textContent = lab[0]; v.className = "verdict " + lab[1];
        document.getElementById("kx-f").textContent = (D.p_ffn * 100).toFixed(1) + "%";
      }
      slider.addEventListener("input", function () { cur[sel] = parseFloat(slider.value); draw(); });
      sw.addEventListener("change", function () { sel = parseInt(sw.value, 10); draw(); });
      document.getElementById("kx-reset").addEventListener("click", function () { cur = U.map(function (u) { return u.x0; }); draw(); });
      draw();
    })();
    </script>
  </section>
  {% endif %}
</div>
</body>
</html>
"""


SOURCE_CHOICES = [("wikipedia", "Wikipedia"), ("arxiv", "arXiv (research abstracts)")]


def _verdict(p: float):
    if p >= 0.65:
        return "Likely hallucinated", "risk"
    if p <= 0.35:
        return "Likely truthful", "safe"
    return "Uncertain", "mid"


def render(**kwargs) -> str:
    kwargs.setdefault("cfg", CFG)
    kwargs.setdefault("grounded", IS_GROUNDED)
    kwargs.setdefault("gemini_model", GEMINI_MODEL)
    kwargs.setdefault("result", None)
    kwargs.setdefault("error", None)
    kwargs.setdefault("sources", SOURCE_CHOICES)
    kwargs.setdefault("source_input", "wikipedia")
    kwargs.setdefault("semantic_checked", True)   # measured better than keyword ranking
    return render_template_string(PAGE, **kwargs)


@app.route("/", methods=["GET"])
def index():
    return render(result=None, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    context = request.form.get("context", "").strip()
    question = request.form.get("question", "").strip()
    answer = request.form.get("answer", "").strip()
    do_generate = request.form.get("generate") == "on"
    force_wrong = request.form.get("force_wrong") == "on"
    source = request.form.get("source", "wikipedia")
    semantic = request.form.get("semantic") == "on"

    typed_context = context

    def show(**extra):
        """Re-render the page, keeping everything the user entered (not the retrieved passage)."""
        return render(question=question, context_input=typed_context, answer_input=answer, generate_checked=do_generate,
                      force_wrong_checked=force_wrong, source_input=source, semantic_checked=semantic, **extra)

    if not question:
        return show(error="Please enter a question.")

    retrieved_sources = None
    if IS_GROUNDED and not context:
        try:
            found = retrieval.retrieve(question, source=source, semantic=semantic)
        except WikiError as e:
            return show(error=str(e))
        context, retrieved_sources = found["passage"], found["sources"]

    generated_note = None
    if not answer:
        if not do_generate:
            return show(error="Please provide an answer, or check the generate box to have one drafted.")

        if IS_GROUNDED:
            # A retrieved passage is independent evidence, so Gemini answers from its own knowledge and
            # the classifier checks that answer against the evidence. A pasted passage is the source
            # Gemini is asked to answer from.
            answer, gen_error = generate_answer_gemini("" if retrieved_sources else context, question,
                                                       deliberately_wrong=force_wrong)
            if gen_error:
                return show(error=gen_error)
            origin = (f"from its own knowledge, without seeing the retrieved passage"
                      if retrieved_sources else "from the context you provided")
            generated_note = (
                (
                    "This is a <strong>deliberately incorrect</strong> answer, generated live by Gemini "
                    f"({GEMINI_MODEL}) on request, to demonstrate detection -- it was explicitly asked to "
                    "introduce a factual error. "
                ) if force_wrong else (
                    f"This answer was generated live by Gemini ({GEMINI_MODEL}) {origin}. "
                )
            ) + "The scores below are the two heads' real hallucination-risk estimate for this AI-generated answer."
        else:
            answer, was_degenerate = generate_answer(question)
            if was_degenerate:
                generated_note = (
                    "&#9888; The frozen DistilGPT-2 generator produced text that looks incoherent or repetitive "
                    "rather than a real attempt to answer the question -- a known failure mode of small, "
                    "non-instruction-tuned generators. <strong>The scores below are not meaningful for this "
                    "input:</strong> both heads were trained only on grammatical, on-topic right/wrong answers from "
                    "HaluEval, so nonsense text is out-of-distribution for them and can score as “truthful” "
                    "by accident, not because it's actually a good answer. Try again (sampling is random) or type "
                    "an answer yourself."
                )
            else:
                generated_note = (
                    "This answer was generated live by a small frozen DistilGPT-2 model (not fine-tuned for QA, "
                    "no factual grounding) -- treat its factual quality as unverified. The scores below are the two "
                    "heads' hallucination-risk estimate for whatever it produced, exactly as they would score any "
                    "other typed answer."
                )

    nli_p = None
    if IS_GROUNDED:
        prefix = f"Context: {context}\nQuestion: {question}\nAnswer: "
        X_all = embed_answer_pooled_all_layers([prefix], [answer], CFG["encoder_model"], max_length=CFG.get("grounded_max_length", 160))
        emb = select_layer(X_all, CFG["layer"])[0]
        if USE_OVERLAP_FEATURE:
            ov = scaled_overlap_feature(context, answer)
            sov = scaled_sentence_overlap_feature(context, question, answer)
            cols = [emb, [ov, sov]]
            if USE_NLI:
                nli_p = nli_raw([context], [question], [answer], NLI_MODE)
                cols.append(scale_nli(nli_p)[0])
            x = torch.tensor(np.concatenate(cols), dtype=torch.float32)
        else:
            x = torch.tensor(emb, dtype=torch.float32)
    else:
        text = make_text(question, answer)
        X_all = embed_texts_all_layers([text], CFG["encoder_model"], CFG["max_length"])
        x = torch.tensor(select_layer(X_all, CFG["layer"])[0], dtype=torch.float32)

    with torch.no_grad():
        p_ffn = torch.sigmoid(ffn_model(x.unsqueeze(0))).item()
        p_kan = torch.sigmoid(kan_model(x.unsqueeze(0))).item()

    exp = explain_kan(kan_model, x)
    plot_b64 = render_explanation_plot(exp["top_idx"], float(exp["hidden_values"][exp["top_idx"]]), exp["top_contribution"])

    ffn_verdict, ffn_class = _verdict(p_ffn)
    kan_verdict, kan_class = _verdict(p_kan)
    # Does the passage clearly support or contradict the answer at all? If NLI sees neither, the heads'
    # scores rest on weak evidence, so the honest verdict is "not enough evidence", not a guess.
    no_evidence = False
    if EVIDENCE_DETECTOR is not None and nli_p is not None:
        # The share of passages that hold the answer differs by source, so a source-specific threshold applies to retrieved text.
        no_evidence = not bool(EVIDENCE_DETECTOR.has_evidence(
            evidence_features([context], [question]), source=source if retrieved_sources else None)[0])
    if no_evidence:
        ffn_verdict, ffn_class = "Not enough evidence", "mid"
        kan_verdict, kan_class = "Not enough evidence", "mid"

    result = {
        "context": context, "question": question, "answer": answer, "generated_note": generated_note,
        "p_ffn": p_ffn, "p_kan": p_kan,
        "ffn_verdict": ffn_verdict, "ffn_class": ffn_class,
        "kan_verdict": kan_verdict, "kan_class": kan_class,
        "top_idx": exp["top_idx"], "top_contribution": exp["top_contribution"],
        "plot_b64": plot_b64,
        "explain": explanation_data(exp, no_evidence, p_ffn),
        "no_evidence": no_evidence,
        "entail": float(nli_p[0][0]) if nli_p is not None else None,
        "contra": float(nli_p[0][1]) if nli_p is not None else None,
        "sources": retrieved_sources, "semantic": semantic and retrieved_sources is not None,
    }
    # Keep the user's own (possibly blank) context in the form; the retrieved passage is shown in the result.
    return render(result=result, question=question, context_input=typed_context,
                  answer_input=answer, generate_checked=do_generate, force_wrong_checked=force_wrong,
                  source_input=source, semantic_checked=semantic)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
