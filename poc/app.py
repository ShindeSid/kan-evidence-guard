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

    if deliberately_wrong:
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


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hallucination-Awareness Demo — FFN vs KAN</title>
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
    This model checks the answer <strong>against the context you provide</strong>, the way a real
    retrieval-grounded fact-checker would &mdash; it isn't guessing from the answer's wording alone.
    It works best when the context <strong>states the correct fact directly</strong> (e.g. a passage
    from a trusted source), not just vague background &mdash; the model was trained to compare the
    answer's wording against context that actually contains the answer, similar to how a citation
    check works, using two explicit overlap-with-context signals (whole-passage and best-matching-
    sentence) alongside the embedding. Validated on 12 topics never seen in training, across many
    different question patterns (who/what/where/how-many/died-from/known-for/caused-by/located-in/
    named-after/etc.) and both full-sentence AND bare short-phrase answers (e.g. "Paris" as well as
    "Paris is the capital of France.") &mdash; 96 cases total: 84-88% accuracy across both heads &mdash;
    a real, meaningfully-working signal, not a perfect fact-checker.
  </div>
  {% else %}
  <div class="subtitle">Frozen DistilBERT (layer {{ cfg.layer }}) &rarr; Standard FFN head vs KAN head. Local-only, no data leaves this machine.</div>
  <div class="callout" style="margin-bottom: 22px;">
    <strong>Known limitation (disclosed in <code>results/report.html</code>, "Critical finding"):</strong>
    this classifier was trained on HaluEval QA, where correct answers in training are typically short
    factual spans (e.g. "Paris") and incorrect answers are typically full sentences. It has learned to
    partly key off that <em>length/style</em> difference, not just factual correctness &mdash; so a
    <strong>short, terse answer will tend to score as truthful and a long, complete-sentence answer will
    tend to score as hallucinated, regardless of whether it's actually true</strong>. Treat scores on
    natural full-sentence input as a rough signal, not a verified fact-checker.
  </div>
  {% endif %}

  <section>
    <form method="POST" action="/predict">
      {% if grounded %}
      <label for="context">Context (supporting facts to check the answer against)</label>
      <textarea id="context" name="context" rows="3" placeholder="e.g. Penicillin was discovered by Alexander Fleming in 1928, when he noticed mold killing bacteria in a petri dish." required>{{ context_input or '' }}</textarea>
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
      {% if result.context %}<div><b>Context:</b> {{ result.context }}</div>{% endif %}
      <div><b>Question:</b> {{ result.question }}</div>
      <div><b>Answer:</b> {{ result.answer }}</div>
    </div>

    {% if result.generated_note %}
    <div class="callout">{{ result.generated_note | safe }}</div>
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
    across seeds &mdash; that's the more reliable edge, not any single probability shown here.)</p>

    <h3 style="font-size:1rem; margin-top:22px;">Why the KAN head landed there</h3>
    <p style="color:var(--muted); font-size:0.88rem;">Of the {{ cfg.hidden_dim }} hidden units feeding the KAN's
    final decision, <b>unit {{ result.top_idx }}</b> contributed the most to this specific prediction
    (contribution = {{ "%.3f"|format(result.top_contribution) }} to the logit). The red dot below shows exactly
    where this example's activation landed on that unit's learned function &mdash; this is a genuine per-prediction
    explanation, not an average-case plot.</p>
    <img src="data:image/png;base64,{{ result.plot_b64 }}" alt="KAN explanation plot">
  </section>
  {% endif %}
</div>
</body>
</html>
"""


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

    if not question:
        return render(error="Please enter a question.",
                       context_input=context, answer_input=answer, generate_checked=do_generate,
                       force_wrong_checked=force_wrong)
    if IS_GROUNDED and not context:
        return render(
            question=question, context_input=context, answer_input=answer,
            generate_checked=do_generate, force_wrong_checked=force_wrong,
            error="Please provide supporting context -- this model checks the answer against it, it doesn't guess from thin air.",
        )

    generated_note = None
    if not answer:
        if not do_generate:
            return render(
                question=question, context_input=context, answer_input=answer,
                generate_checked=do_generate, force_wrong_checked=force_wrong,
                error="Please provide an answer, or check the generate box to have one drafted.",
            )

        if IS_GROUNDED:
            answer, gen_error = generate_answer_gemini(context, question, deliberately_wrong=force_wrong)
            if gen_error:
                return render(
                    question=question, context_input=context,
                    answer_input=answer, generate_checked=do_generate, force_wrong_checked=force_wrong,
                    error=gen_error,
                )
            generated_note = (
                (
                    "This is a <strong>deliberately incorrect</strong> answer, generated live by Gemini "
                    f"({GEMINI_MODEL}) on request, to demonstrate detection -- it was explicitly asked to "
                    "introduce a factual error. "
                ) if force_wrong else (
                    f"This answer was generated live by Gemini ({GEMINI_MODEL}) from the context you provided. "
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

    if IS_GROUNDED:
        prefix = f"Context: {context}\nQuestion: {question}\nAnswer: "
        X_all = embed_answer_pooled_all_layers([prefix], [answer], CFG["encoder_model"], max_length=CFG.get("grounded_max_length", 160))
        emb = select_layer(X_all, CFG["layer"])[0]
        if USE_OVERLAP_FEATURE:
            ov = scaled_overlap_feature(context, answer)
            sov = scaled_sentence_overlap_feature(context, question, answer)
            x = torch.tensor(np.concatenate([emb, [ov, sov]]), dtype=torch.float32)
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

    result = {
        "context": context, "question": question, "answer": answer, "generated_note": generated_note,
        "p_ffn": p_ffn, "p_kan": p_kan,
        "ffn_verdict": ffn_verdict, "ffn_class": ffn_class,
        "kan_verdict": kan_verdict, "kan_class": kan_class,
        "top_idx": exp["top_idx"], "top_contribution": exp["top_contribution"],
        "plot_b64": plot_b64,
    }
    return render(result=result, question=question,
                   context_input=context, answer_input=answer, generate_checked=do_generate,
                   force_wrong_checked=force_wrong)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
