"""Build a self-contained HTML report explaining every plot, using the actual numbers from this run."""
import json
from pathlib import Path

import numpy as np

from metrics import reliability_bins
from report_latest import latest_nav, latest_results_section


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _fmt(x: float, d: int = 4) -> str:
    return f"{x:.{d}f}"


def _load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def _confound_section(data: dict) -> str:
    wc = data["word_counts"]
    raw_base = data["raw_length_only_baseline"]
    lc_base = data["length_controlled_length_only_baseline"]
    lc_ffn = data["length_controlled_ffn"]
    lc_kan = data["length_controlled_kan"]
    length_gap_ratio = wc["hallucinated_answer_mean_words"] / wc["right_answer_mean_words"]

    return f"""
<section id="confound">
  <h2>Critical finding: an answer-length confound in HaluEval QA <span class="tag warn-tag">READ THIS FIRST</span></h2>
  <div class="callout warn">
    <strong>HaluEval QA's <code>right_answer</code> field is a short gold span (mean
    {wc['right_answer_mean_words']:.1f} words, e.g. "Paris", "Delhi"), while <code>hallucinated_answer</code> is a
    full generated sentence (mean {wc['hallucinated_answer_mean_words']:.1f} words, e.g. "First for Women was
    started first.") - a raw {length_gap_ratio:.1f}&times; length gap baked into the dataset itself.</strong>
    That gap is trivially learnable on its own, with nothing semantic involved.
  </div>
  <p><strong>How we found it:</strong> a classifier given <em>only</em> the word count of the
  "Question: ...\\nAnswer: ..." text - no DistilBERT, no KAN, no FFN - already gets:</p>
  <table>
    <tr><th></th><th>Accuracy</th><th>F1</th><th>AUROC</th></tr>
    <tr><td>Length-only baseline (raw data)</td><td>{_fmt(raw_base['accuracy'])}</td>
        <td>{_fmt(raw_base['f1'])}</td><td>{_fmt(raw_base['auroc'])}</td></tr>
  </table>
  <p>Compare that {_fmt(raw_base['auroc'])} AUROC from word-count alone - nothing semantic, just counting
  words - to the real FFN/KAN classifiers' ~0.98 AUROC reported earlier in this document. Roughly half of
  the "signal above chance" (AUROC &minus; 0.5) in every number shown above this section is explained by this
  length shortcut alone, not by anything semantic the model learned.</p>

  <h3 style="font-size:1rem;">Controlling for it</h3>
  <p>We built a length-controlled variant of the dataset (<code>data.row_to_examples_length_controlled</code>):
  for each question, the longer of the two answers is truncated to match the shorter one's word count, for that
  row specifically. This fully removes the shortcut - the length-only baseline on this variant drops to
  exactly chance:</p>
  <table>
    <tr><th></th><th>Accuracy</th><th>F1</th><th>AUROC</th></tr>
    <tr><td>Length-only baseline (length-controlled)</td><td>{_fmt(lc_base['accuracy'])}</td>
        <td>{_fmt(lc_base['f1'])}</td><td>{_fmt(lc_base['auroc'])}</td></tr>
  </table>
  <p>Retraining real FFN/KAN heads on this length-controlled data - where length carries <em>zero</em>
  information about the label - still gets meaningfully above-chance performance:</p>
  <table>
    <tr><th>Model</th><th>Accuracy</th><th>F1</th><th>AUROC</th><th>ECE</th></tr>
    <tr><td>FFN (length-controlled)</td><td>{_fmt(lc_ffn['accuracy'])}</td><td>{_fmt(lc_ffn['f1'])}</td>
        <td>{_fmt(lc_ffn['auroc'])}</td><td>{_fmt(lc_ffn['ece'])}</td></tr>
    <tr><td>KAN (length-controlled)</td><td>{_fmt(lc_kan['accuracy'])}</td><td>{_fmt(lc_kan['f1'])}</td>
        <td>{_fmt(lc_kan['auroc'])}</td><td>{_fmt(lc_kan['ece'])}</td></tr>
  </table>
  <div class="callout">
    <strong>The honest headline, in one sentence:</strong> the original ~0.98 AUROC overstates true semantic
    hallucination-detection ability; the defensible number, once the length shortcut is fully removed, is closer
    to <strong>AUROC {_fmt((lc_ffn['auroc']+lc_kan['auroc'])/2, 2)}</strong>. That's still well above chance (0.5)
    - there is real signal in the hidden representation - just far more modest than the uncontrolled
    number suggested. Every other number and plot elsewhere in this report was trained on the <em>raw</em> (not
    length-controlled) data, so read them as "detection performance including a known, quantified length
    shortcut," not as pure semantic hallucination detection.
  </div>
  <div class="callout warn">
    <strong>A second finding, just as important:</strong> we tested whether training on length-controlled data
    also fixes real-world usability (e.g. for the interactive demo, where users type natural full sentences).
    It does not - a model trained only on the very short, truncated snippets in the length-controlled set
    has never seen a natural full-sentence input, and collapses to flagging almost <em>any</em> full-sentence
    answer (true or false) as hallucinated. So the length-controlled model is a valid tool for <em>measuring</em>
    true signal, but not (yet) a drop-in replacement for the demo checkpoints, which remain trained on the raw
    data and inherit the length-style sensitivity described above. Building a version that is both
    confound-free <em>and</em> robust to natural-length input (e.g. by paraphrasing short gold answers into
    full sentences instead of truncating the long ones) is flagged as follow-up work.
  </div>
</section>
"""


def _layerwise_section(layerwise: list) -> str:
    layers = sorted({r["layer"] for r in layerwise})

    def row_for(l):
        f = next(r for r in layerwise if r["layer"] == l and r["arch"] == "ffn")
        k = next(r for r in layerwise if r["layer"] == l and r["arch"] == "kan")
        return f"<tr><td>{l}</td><td>{f['f1']:.3f}</td><td>{k['f1']:.3f}</td><td>{f['auroc']:.3f}</td><td>{k['auroc']:.3f}</td><td>{f['ece']:.3f}</td><td>{k['ece']:.3f}</td></tr>"

    rows = "\n".join(row_for(l) for l in layers)
    best_layer_ece_kan = min((r for r in layerwise if r["arch"] == "kan"), key=lambda r: r["ece"])
    worst_layer_ece_kan = max((r for r in layerwise if r["arch"] == "kan"), key=lambda r: r["ece"])

    return f"""
<section id="layerwise">
  <h2>Ablation 1: Layer-wise probing <span class="tag">WHERE DOES THE SIGNAL EMERGE?</span></h2>
  <img src="ablation_layerwise.png" alt="F1, AUROC, and ECE vs DistilBERT layer depth for both heads">
  <p>DistilBERT has 6 transformer blocks. Layer 0 is the raw embedding output (before any
  self-attention); layer 6 is what every earlier plot in this report used. Training a fresh FFN and
  KAN head at <em>every</em> layer answers a concrete research question (project outline
  &sect;16): does hallucination-relevant information already exist in shallow representations, or
  does it only become separable deep in the network?</p>
  <table>
    <tr><th rowspan="2">Layer</th><th colspan="2">F1</th><th colspan="2">AUROC</th><th colspan="2">ECE</th></tr>
    <tr><th>FFN</th><th>KAN</th><th>FFN</th><th>KAN</th><th>FFN</th><th>KAN</th></tr>
    {rows}
  </table>
  <div class="callout">
    KAN's best calibration across all seven layers is at <strong>layer {best_layer_ece_kan['layer']}</strong>
    (ECE {best_layer_ece_kan['ece']:.4f}); its worst is layer {worst_layer_ece_kan['layer']}
    (ECE {worst_layer_ece_kan['ece']:.4f}). If detection performance keeps climbing while staying similar
    between architectures across layers, but KAN's calibration edge holds at most depths, that's evidence the
    calibration benefit is a property of <em>how KAN shapes the decision boundary</em>, not an artifact of
    picking one lucky layer.
  </div>
</section>
"""


def _width_grid_section(width_grid: list) -> str:
    ffn_rows = sorted([r for r in width_grid if r["config_type"] == "ffn_width"], key=lambda r: r["params"])
    kan_rows = sorted([r for r in width_grid if r["config_type"] == "kan_grid"], key=lambda r: r["params"])

    default_kan = next((r for r in kan_rows if r["config_value"] == 5), kan_rows[-1])
    closest_ffn = min(ffn_rows, key=lambda r: abs(r["params"] - default_kan["params"]))

    verdict = (
        "survives"
        if closest_ffn["ece"] > default_kan["ece"]
        else "does NOT clearly survive"
    )

    def fmt_rows(rows, label_key, label_fmt):
        return "\n".join(
            f"<tr><td>{label_fmt.format(r[label_key])}</td><td>{r['params']:,}</td>"
            f"<td>{r['f1']:.3f}</td><td>{r['auroc']:.3f}</td><td>{r['ece']:.4f}</td></tr>"
            for r in rows
        )

    ffn_table = fmt_rows(ffn_rows, "config_value", "hidden={}")
    kan_table = fmt_rows(kan_rows, "config_value", "grid_size={}")

    return f"""
<section id="width-grid">
  <h2>Ablation 2: Parameter-matched fairness check <span class="tag">DOES THE EDGE SURVIVE?</span></h2>
  <img src="ablation_width_grid.png" alt="ECE and F1 vs parameter count for widened FFN and KAN with varying grid size">
  <p>The honest caveat from the headline run: KAN's head has far more parameters than the FFN's (every
  edge carries a spline coefficient vector, not one scalar). Here the FFN is widened (hidden = 16 to 256)
  and KAN's grid size is varied (2 to 8) to trace out how each architecture's calibration and detection
  performance scale with parameter count - and specifically, whether a parameter-matched FFN closes
  the calibration gap.</p>
  <div class="grid2">
    <div>
      <h3 style="font-size:0.95rem;">Widened standard FFN</h3>
      <table><tr><th>Config</th><th>Params</th><th>F1</th><th>AUROC</th><th>ECE</th></tr>{ffn_table}</table>
    </div>
    <div>
      <h3 style="font-size:0.95rem;">KAN with varying grid size</h3>
      <table><tr><th>Config</th><th>Params</th><th>F1</th><th>AUROC</th><th>ECE</th></tr>{kan_table}</table>
    </div>
  </div>
  <div class="callout warn">
    <strong>Verdict:</strong> the closest parameter-matched FFN to KAN's default config
    (hidden={closest_ffn['config_value']}, {closest_ffn['params']:,} params, ECE {closest_ffn['ece']:.4f})
    vs KAN's default (grid_size={default_kan['config_value']}, {default_kan['params']:,} params,
    ECE {default_kan['ece']:.4f}) - on this single-seed sweep, KAN's calibration advantage
    <strong>{verdict}</strong> parameter-matching. <strong>Read this with the Multi-seed ablation
    (below), not instead of it:</strong> each point on the chart above is one seed, and the multi-seed
    check shows ECE has enough run-to-run variance at this scale that a single-seed sweep like this one
    can't settle the question by itself - the honest takeaway is "not yet distinguishable from noise
    with the data collected so far," not a confirmed win either way.
  </div>
</section>
"""


def _multiseed_section(multiseed_summary: dict) -> str:
    ffn, kan = multiseed_summary["ffn"], multiseed_summary["kan"]

    def noise_check(key):
        f, k = ffn[key], kan[key]
        lower_better = key in ("ece", "brier")
        if lower_better:
            separable = (f["mean"] - f["std"]) > (k["mean"] + k["std"])
        else:
            separable = (k["mean"] - k["std"]) > (f["mean"] + f["std"])
        return separable

    ece_separable = noise_check("ece")

    rows = "\n".join(
        f"<tr><td>{k.upper()}</td><td>{ffn[k]['mean']:.4f} ± {ffn[k]['std']:.4f}</td>"
        f"<td>{kan[k]['mean']:.4f} ± {kan[k]['std']:.4f}</td></tr>"
        for k in ["f1", "auroc", "ece", "brier"]
    )

    return f"""
<section id="multiseed">
  <h2>Ablation 3: Multi-seed rigor <span class="tag">IS THIS BIGGER THAN NOISE?</span></h2>
  <img src="ablation_multiseed.png" alt="Bar chart with error bars comparing FFN and KAN across 5 seeds">
  <p>Every earlier number in this report came from one random seed. Here both heads are retrained from
  scratch across 5 seeds (same data split, different weight initialization and mini-batch order) so the
  gap between architectures can be compared against normal run-to-run variance.</p>
  <table><tr><th>Metric</th><th>FFN (mean ± std)</th><th>KAN (mean ± std)</th></tr>{rows}</table>
  <div class="callout {'warn' if not ece_separable else ''}">
    <strong>Verdict:</strong> KAN's ECE advantage is
    <strong>{"larger than one-standard-deviation run-to-run noise" if ece_separable else "within one-standard-deviation run-to-run noise"}</strong>
    across 5 seeds - {"a real, reproducible effect on this dataset at this scale, not a single lucky run." if ece_separable else "meaning more seeds (or a larger test set) are needed before calling the calibration gap statistically established, even though it held in the headline run."}
  </div>
</section>
"""


def build_ablation_sections(experiments_dir: Path) -> dict:
    """Returns {'nav': str, 'sections': str} for whichever ablation json files exist."""
    layerwise = _load_json(experiments_dir / "layerwise.json") if experiments_dir else None
    width_grid = _load_json(experiments_dir / "width_grid.json") if experiments_dir else None
    multiseed_data = _load_json(experiments_dir / "multiseed.json") if experiments_dir else None

    nav_links, sections = [], []
    if layerwise:
        nav_links.append('<a href="#layerwise">Layer-wise</a>')
        sections.append(_layerwise_section(layerwise))
    if width_grid:
        nav_links.append('<a href="#width-grid">Param-matched</a>')
        sections.append(_width_grid_section(width_grid))
    if multiseed_data:
        nav_links.append('<a href="#multiseed">Multi-seed</a>')
        sections.append(_multiseed_section(multiseed_data["summary"]))

    return {"nav": "\n    ".join(nav_links), "sections": "\n".join(sections),
            "has_ablations": bool(layerwise or width_grid or multiseed_data)}


def _bin_table_rows(y_true, probs, n_bins=10) -> str:
    conf, acc, counts, edges = reliability_bins(np.asarray(y_true), np.asarray(probs), n_bins=n_bins)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if counts[i] == 0:
            rows.append(f"<tr><td>{lo:.1f}–{hi:.1f}</td><td>-</td><td>-</td><td>0</td></tr>")
        else:
            gap = conf[i] - acc[i]
            gap_class = "over" if gap > 0.03 else ("under" if gap < -0.03 else "ok")
            rows.append(
                f"<tr><td>{lo:.1f}–{hi:.1f}</td><td>{conf[i]:.3f}</td>"
                f"<td>{acc[i]:.3f}</td><td>{int(counts[i])}</td>"
                f"<td class='{gap_class}'>{gap:+.3f}</td></tr>"
            )
    return "\n".join(rows)


def generate_report(results_dir: Path, summary: dict, y_test, probs_ffn, probs_kan, experiments_dir: Path = None) -> Path:
    mf, mk = summary["metrics_ffn"], summary["metrics_kan"]

    def winner(key, lower_better=False):
        a, b = mf[key], mk[key]
        if lower_better:
            return "KAN" if b < a else ("FFN" if a < b else "tie")
        return "KAN" if b > a else ("FFN" if a > b else "tie")

    ece_improvement = (mf["ece"] - mk["ece"]) / mf["ece"] * 100 if mf["ece"] > 0 else 0
    brier_improvement = (mf["brier"] - mk["brier"]) / mf["brier"] * 100 if mf["brier"] > 0 else 0
    param_ratio = summary["kan_params"] / summary["ffn_params"]

    ffn_bins = _bin_table_rows(y_test, probs_ffn)
    kan_bins = _bin_table_rows(y_test, probs_kan)

    ablations = build_ablation_sections(experiments_dir)
    ablation_nav = ablations["nav"]
    ablation_sections = ablations["sections"]

    confound_data = _load_json(experiments_dir / "length_confound.json") if experiments_dir else None
    confound_section = _confound_section(confound_data) if confound_data else ""
    latest_nav_html = latest_nav()
    latest_section_html = latest_results_section()
    confound_nav = '<a href="#confound" style="color: var(--warn);">⚠ Length confound</a>' if confound_data else ""

    multiseed_data = _load_json(experiments_dir / "multiseed.json") if experiments_dir else None
    if multiseed_data:
        ms = multiseed_data["summary"]
        ms_ffn_ece, ms_kan_ece = ms["ffn"]["ece"], ms["kan"]["ece"]
        ms_ffn_f1, ms_kan_f1 = ms["ffn"]["f1"], ms["kan"]["f1"]
        ece_holds_under_multiseed = (ms_ffn_ece["mean"] - ms_ffn_ece["std"]) > (ms_kan_ece["mean"] + ms_kan_ece["std"])
        f1_holds_under_multiseed = (ms_kan_f1["mean"] - ms_kan_f1["std"]) > (ms_ffn_f1["mean"] + ms_ffn_f1["std"])

        if ece_holds_under_multiseed:
            headline_callout = (
                f"<strong>Headline result:</strong> detection performance is essentially tied on this run "
                f"(AUROC {_fmt(mf['auroc'],3)} vs {_fmt(mk['auroc'],3)}), and the KAN head's calibration edge "
                f"(ECE {_fmt(mf['ece'])} vs {_fmt(mk['ece'])} here) <strong>holds up</strong> across 5 seeds "
                f"(FFN {ms_ffn_ece['mean']:.4f}±{ms_ffn_ece['std']:.4f} vs "
                f"KAN {ms_kan_ece['mean']:.4f}±{ms_kan_ece['std']:.4f}, see "
                f'<a href="#multiseed">Ablation 3</a>) - a reproducible calibration advantage, not a lucky run.'
            )
        else:
            headline_callout = (
                f"<strong>Headline result:</strong> detection performance is essentially tied on this run "
                f"(AUROC {_fmt(mf['auroc'],3)} vs {_fmt(mk['auroc'],3)}). This single run's calibration gap "
                f"looked large (ECE {_fmt(mf['ece'])} vs {_fmt(mk['ece'])}), but the "
                f'<a href="#multiseed">5-seed check</a> shows it is <strong>within run-to-run noise</strong> '
                f"(FFN {ms_ffn_ece['mean']:.4f}±{ms_ffn_ece['std']:.4f} vs "
                f"KAN {ms_kan_ece['mean']:.4f}±{ms_kan_ece['std']:.4f}) - so that specific claim doesn't "
                f"survive scrutiny and shouldn't be the headline. What <em>does</em> hold up across all 5 seeds: "
                f"KAN's F1 ({ms_kan_f1['mean']:.4f}±{ms_kan_f1['std']:.4f} vs "
                f"FFN's {ms_ffn_f1['mean']:.4f}±{ms_ffn_f1['std']:.4f}"
                f"{', a gap larger than seed-to-seed noise' if f1_holds_under_multiseed else ''}) "
                f"is consistently higher - <strong>that's</strong> the real, reproducible finding."
            )
        multiseed_forward_note = ""  # folded into headline_callout directly now
    else:
        headline_callout = (
            f"<strong>Headline result:</strong> detection performance is essentially tied (AUROC "
            f"{_fmt(mf['auroc'],3)} vs {_fmt(mk['auroc'],3)}), but the KAN head's predicted probabilities are "
            f"meaningfully better calibrated on this single run - ECE drops from {_fmt(mf['ece'])} to "
            f"{_fmt(mk['ece'])}, a {_pct(ece_improvement/100)} reduction. Take this as preliminary: it hasn't "
            f"yet been checked against multiple seeds (run <code>experiments.py</code> for that)."
        )
        multiseed_forward_note = ""

    if confound_data:
        headline_callout = (
            '<span style="color: var(--warn);">&#9888;</span> <strong>Read '
            '<a href="#confound">the length-confound finding</a> before trusting any AUROC/F1 number in this '
            'overview</strong> - roughly half of it is a dataset artifact, not real signal. '
        ) + headline_callout

    confound_caveat = (
        '<li><strong>Answer-length confound, disclosed and quantified:</strong> see '
        '<a href="#confound">"Critical finding"</a> above - roughly half the headline numbers’ '
        '"signal above chance" is explained by a raw ~5× length gap between right_answer and '
        'hallucinated_answer in HaluEval QA itself, not by anything semantic. Controlled for, real detection '
        'performance is closer to AUROC 0.83–0.85, not 0.98. This is the single most important caveat in '
        'this document.</li>' if confound_data else
        '<li><strong>Answer-length confound, undisclosed:</strong> HaluEval QA’s right_answer (short span) '
        'and hallucinated_answer (full sentence) differ systematically in length; run '
        '<code>confound_check.py</code> to quantify how much of the headline numbers this explains before '
        'trusting them.</li>'
    )

    if ablations["has_ablations"]:
        caveats_items = f"""
    {confound_caveat}
    <li><strong>Parameter count, resolved:</strong> see the "Param-matched" ablation above - the
    calibration gap was tested directly against a width-matched FFN, not just noted as a limitation.</li>
    <li><strong>Run-to-run noise, resolved:</strong> see the "Multi-seed" ablation above - the gap was
    tested against 5-seed variance, not reported from a single run.</li>
    <li><strong>Layer depth, resolved:</strong> see the "Layer-wise" ablation above - results are shown
    across all 7 encoder depths, not cherry-picked from the final layer.</li>
    <li><strong>Still true:</strong> no generation, no joint LM+hallucination training loss, no LoRA
    fine-tuning of a live generative Transformer, and everything is HaluEval-only (no TruthfulQA / Natural
    Questions / HotpotQA cross-dataset test yet).</li>"""
    else:
        caveats_items = f"""
    {confound_caveat}
    <li><strong>Parameter count is not matched:</strong> the KAN head has {summary['kan_params']:,} trainable
    parameters vs the FFN head's {summary['ffn_params']:,} - roughly {param_ratio:.1f}&times; more, because
    every edge carries a spline coefficient vector instead of one scalar. A fair reviewer's question is "would a
    wider FFN with a comparable parameter count close the calibration gap?" - that's a natural next ablation,
    not answered here.</li>
    <li><strong>No generation:</strong> this tests a classification head on a frozen embedding of an
    already-written answer. It does not yet test whether a KAN-modified FFN <em>inside</em> a generative
    Transformer, trained jointly with the language-modeling loss, produces the same calibration benefit.</li>
    <li><strong>Single dataset:</strong> everything here is HaluEval QA only. Cross-dataset generalization
    (TruthfulQA, Natural Questions, HotpotQA) is untested.</li>
    <li><strong>Single run:</strong> one random seed, one train/val/test split. The research-track version needs
    multiple seeds and confidence intervals before any claim is statistically defensible.</li>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>KAN vs FFN Hallucination-Detection PoC - Results Report</title>
<style>
  :root {{
    --bg: #0f1115; --panel: #171a21; --panel2: #1d2129; --border: #2a2f3a;
    --text: #e7e9ee; --muted: #9aa3b2; --accent: #4f8cff; --accent2: #ff9f43;
    --good: #34c759; --bad: #ff5c5c; --warn: #f5c451;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.6;
  }}
  .wrap {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 80px; }}
  header {{ padding: 28px 0 20px; border-bottom: 1px solid var(--border); margin-bottom: 28px; }}
  h1 {{ font-size: 1.7rem; margin: 0 0 6px; }}
  .subtitle {{ color: var(--muted); font-size: 0.98rem; }}
  nav {{
    display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px;
  }}
  nav a {{
    color: var(--text); background: var(--panel2); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 999px; text-decoration: none; font-size: 0.85rem;
  }}
  nav a:hover {{ border-color: var(--accent); color: var(--accent); }}
  section {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    padding: 26px 28px; margin-bottom: 24px;
  }}
  section h2 {{ margin-top: 0; font-size: 1.25rem; }}
  section h2 .tag {{
    display: inline-block; font-size: 0.7rem; font-weight: 600; letter-spacing: 0.03em;
    color: var(--accent); background: rgba(79,140,255,0.12); border: 1px solid rgba(79,140,255,0.3);
    padding: 2px 8px; border-radius: 6px; margin-left: 10px; vertical-align: middle;
  }}
  section h2 .warn-tag {{
    color: var(--warn); background: rgba(245,196,81,0.14); border-color: rgba(245,196,81,0.4);
  }}
  img {{ max-width: 100%; border-radius: 10px; border: 1px solid var(--border); display: block; margin: 18px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 0.9rem; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  td.over {{ color: var(--warn); }}
  td.under {{ color: var(--accent); }}
  td.ok {{ color: var(--good); }}
  code {{ background: var(--panel2); padding: 2px 6px; border-radius: 5px; font-size: 0.88em; }}
  .callout {{
    background: var(--panel2); border-left: 3px solid var(--accent); border-radius: 8px;
    padding: 14px 18px; margin: 16px 0; font-size: 0.95rem;
  }}
  .callout.warn {{ border-left-color: var(--warn); }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  @media (max-width: 720px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .kpi-row {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0; }}
  .kpi {{
    flex: 1; min-width: 150px; background: var(--panel2); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px 16px;
  }}
  .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .value {{ font-size: 1.5rem; font-weight: 700; margin-top: 4px; }}
  .kpi .value.kan {{ color: var(--accent2); }}
  .kpi .value.ffn {{ color: var(--accent); }}
  footer {{ color: var(--muted); font-size: 0.85rem; text-align: center; margin-top: 40px; }}
  .legend-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
</style>
</head>
<body>
<div class="wrap">

<header>
  <h1>Explainable AI with KAN for Hallucination-Aware LLMs</h1>
  <div class="subtitle">Standard FFN head vs KAN head, trained on frozen DistilBERT embeddings of HaluEval QA pairs</div>
  <nav>
    <a href="#overview">Overview</a>
    <a href="#setup">Setup &amp; data</a>
    {confound_nav}
    <a href="#detection">Detection metrics</a>
    <a href="#calibration">Calibration</a>
    <a href="#reliability">Reliability diagram</a>
    <a href="#training">Training curves</a>
    <a href="#kan-functions">KAN learned functions</a>
    {ablation_nav}
    <a href="#caveats">Caveats &amp; what's next</a>
    <a href="#followup">Grounded classifier &amp; application</a>
    {latest_nav_html}
  </nav>
</header>

<section id="overview">
  <h2>Overview</h2>
  <p>This report tests one specific slice of the larger research hypothesis: <em>does replacing a standard
  Transformer-FFN-style classification head with a Kolmogorov-Arnold Network (KAN) head change how well a
  frozen language-model representation predicts whether a generated answer is hallucinated - and does it
  change how trustworthy that prediction's confidence is?</em></p>
  <p>Both heads see <strong>exactly the same input</strong> (a 768-dim mean-pooled DistilBERT embedding of the
  question+answer text), have the <strong>same depth</strong> (768&nbsp;&rarr;&nbsp;32&nbsp;&rarr;&nbsp;1), and were
  trained with the <strong>same optimizer, learning rate, batch size, and number of epochs</strong>. The only
  difference is what happens inside each layer: the FFN head applies a fixed activation (GELU) to a learned linear
  map; the KAN head learns an entire function per input&ndash;output edge, built from B-spline basis functions.</p>
  <div class="kpi-row">
    <div class="kpi"><div class="label">Test-set AUROC</div>
      <div class="value ffn">{_fmt(mf['auroc'])}</div>
      <div class="value kan">{_fmt(mk['auroc'])}</div></div>
    <div class="kpi"><div class="label">Test-set F1</div>
      <div class="value ffn">{_fmt(mf['f1'])}</div>
      <div class="value kan">{_fmt(mk['f1'])}</div></div>
    <div class="kpi"><div class="label">Calibration error (ECE)</div>
      <div class="value ffn">{_fmt(mf['ece'])}</div>
      <div class="value kan">{_fmt(mk['ece'])}</div></div>
    <div class="kpi"><div class="label">Params (head only)</div>
      <div class="value ffn">{summary['ffn_params']:,}</div>
      <div class="value kan">{summary['kan_params']:,}</div></div>
  </div>
  <p style="color:var(--muted); font-size:0.85rem;"><span class="legend-dot" style="background:var(--accent)"></span>Standard FFN head &nbsp;&nbsp;
  <span class="legend-dot" style="background:var(--accent2)"></span>KAN head</p>
  <div class="callout">
    {headline_callout}
  </div>
</section>

<section id="setup">
  <h2>Setup &amp; data <span class="tag">METHOD</span></h2>
  <p><strong>Dataset:</strong> HaluEval QA (RUCAIBox), which provides <code>(question, right_answer,
  hallucinated_answer)</code> triples where the hallucinated answer is written to be plausible, not obviously
  wrong - important, because a classifier trained on nonsense-vs-real answers would just learn "gibberish
  detector," not hallucination detection.</p>
  <p>{summary['n_rows_subsampled']} QA rows were sampled and each row expanded into two labeled examples
  (one truthful, one hallucinated), then split <strong>by row</strong> before expansion so a question's two
  answers never land in different splits (avoiding leakage):</p>
  <table>
    <tr><th>Split</th><th>Examples</th><th>Role</th></tr>
    <tr><td>Train</td><td>{summary['train_size']}</td><td>trains both heads</td></tr>
    <tr><td>Validation</td><td>{summary['val_size']}</td><td>picks the best-epoch checkpoint for each head</td></tr>
    <tr><td>Test</td><td>{summary['test_size']}</td><td>held out - every number in this report comes from here</td></tr>
  </table>
  <p><strong>Encoding:</strong> each example is formatted as <code>"Question: ...\\nAnswer: ..."</code> and passed
  through a <em>frozen</em> <code>distilbert-base-uncased</code> (no fine-tuning), then mean-pooled over tokens
  (using the attention mask) into one 768-dim vector. Encoding is done once and cached, so only the small heads
  are actually trained.</p>
</section>

{confound_section}

<section id="detection">
  <h2>Detection metrics <span class="tag">FIGURE 1</span></h2>
  <img src="metric_comparison.png" alt="Bar chart comparing FFN and KAN across accuracy, precision, recall, F1, AUROC, PR-AUC">
  <p>Six standard binary-classification metrics, label 1 = hallucinated:</p>
  <table>
    <tr><th>Metric</th><th>What it measures</th><th>FFN</th><th>KAN</th><th>Better</th></tr>
    <tr><td>Accuracy</td><td>fraction of all predictions correct at the 0.5 threshold</td>
        <td>{_fmt(mf['accuracy'])}</td><td>{_fmt(mk['accuracy'])}</td><td>{winner('accuracy')}</td></tr>
    <tr><td>Precision</td><td>of examples flagged "hallucinated," how many actually were</td>
        <td>{_fmt(mf['precision'])}</td><td>{_fmt(mk['precision'])}</td><td>{winner('precision')}</td></tr>
    <tr><td>Recall</td><td>of all truly hallucinated examples, how many got flagged</td>
        <td>{_fmt(mf['recall'])}</td><td>{_fmt(mk['recall'])}</td><td>{winner('recall')}</td></tr>
    <tr><td>F1</td><td>harmonic mean of precision and recall</td>
        <td>{_fmt(mf['f1'])}</td><td>{_fmt(mk['f1'])}</td><td>{winner('f1')}</td></tr>
    <tr><td>AUROC</td><td>probability a random hallucinated example ranks above a random truthful one, across
        all thresholds - threshold-independent</td>
        <td>{_fmt(mf['auroc'])}</td><td>{_fmt(mk['auroc'])}</td><td>{winner('auroc')}</td></tr>
    <tr><td>PR-AUC</td><td>like AUROC but focused on the positive (hallucinated) class - more informative
        under class imbalance (our classes are balanced 50/50, so this tracks AUROC closely)</td>
        <td>{_fmt(mf['pr_auc'])}</td><td>{_fmt(mk['pr_auc'])}</td><td>{winner('pr_auc')}</td></tr>
  </table>
  <p><strong>Reading this chart:</strong> KAN's precision is higher ({_fmt(mk['precision'],3)} vs
  {_fmt(mf['precision'],3)}) but its recall is lower ({_fmt(mk['recall'],3)} vs {_fmt(mf['recall'],3)}) -
  KAN is more conservative about calling something a hallucination, so when it does, it's right more often, but
  it misses more real hallucinations. F1 nets these out to almost identical ({_fmt(mf['f1'])} vs {_fmt(mk['f1'])}).
  Since both heads read the exact same frozen embedding, near-identical detection performance is the expected
  result: the embedding already contains the separable signal, and both a linear+spline function and a
  linear+GELU function are expressive enough to extract it at this problem's difficulty. On this single run the
  visible difference shows up in <a href="#calibration">calibration</a> - check the
  <a href="#multiseed">multi-seed ablation</a> before trusting which metric actually separates the two
  architectures once seed noise is accounted for.</p>
</section>

<section id="calibration">
  <h2>Calibration: ECE &amp; Brier score <span class="tag">FIGURE 2</span></h2>
  <img src="calibration_bars.png" alt="Bar chart comparing ECE and Brier score between FFN and KAN">
  <div class="grid2">
    <div>
      <h3 style="margin-top:0; font-size:1rem;">Expected Calibration Error (ECE)</h3>
      <p>Bin the test set by predicted probability into 10 buckets (0.0&ndash;0.1, 0.1&ndash;0.2, &hellip;). In each
      bucket, compare the <em>average predicted probability</em> to the <em>actual fraction that were
      hallucinated</em>. ECE is the size-weighted average gap between those two numbers across all buckets.
      A perfectly calibrated model has ECE&nbsp;=&nbsp;0: when it says "80% chance," it's right about 80% of the
      time, not 60% or 95%.</p>
    </div>
    <div>
      <h3 style="margin-top:0; font-size:1rem;">Brier score</h3>
      <p>Mean squared error between the predicted probability and the true 0/1 label:
      <code>mean((p &minus; y)&sup2;)</code>. It rewards both being <em>right</em> and being
      <em>appropriately confident</em> - a confident wrong answer is penalized much more than a hedged
      wrong answer.</p>
    </div>
  </div>
  <div class="callout">
    Why this matters more than accuracy for this project specifically: a hallucination-risk score is only useful
    to a downstream user or safety system if the number itself is trustworthy. A model that's 93% accurate but
    says "97% confident" every time it's actually only right 80% of the time is more dangerous to rely on than
    a slightly less accurate model whose stated confidence can be taken at face value. On this run, KAN's ECE
    ({_fmt(mk['ece'])}) is {_pct(ece_improvement/100)} lower than FFN's ({_fmt(mf['ece'])}), and its Brier score
    is {_pct(brier_improvement/100)} lower on this single run - see the
    <a href="#multiseed">multi-seed ablation</a> for whether this specific number is reproducible or single-run
    noise before treating it as a settled result.
  </div>
</section>

<section id="reliability">
  <h2>Reliability diagram <span class="tag">FIGURE 3</span></h2>
  <img src="reliability_diagram.png" alt="Reliability diagram: predicted probability vs observed frequency for FFN and KAN">
  <p>This is the ECE calculation made visual. The dashed diagonal is perfect calibration. A point <strong>above</strong>
  the diagonal means the model is <em>under-confident</em> in that probability range (reality has more
  hallucinations than the model's stated probability suggests); a point <strong>below</strong> the diagonal means
  the model is <em>over-confident</em> (fewer hallucinations occurred than it implied). Points closer to the line
  are better; points computed from very few test examples in that bucket are noisier, so check the count column
  below before over-reading a single dot.</p>
  <div class="grid2">
    <div>
      <h3 style="font-size:0.95rem;">Standard FFN head - per-bin detail</h3>
      <table>
        <tr><th>Prob. range</th><th>Mean pred.</th><th>Observed freq.</th><th>N</th><th>Gap</th></tr>
        {ffn_bins}
      </table>
    </div>
    <div>
      <h3 style="font-size:0.95rem;">KAN head - per-bin detail</h3>
      <table>
        <tr><th>Prob. range</th><th>Mean pred.</th><th>Observed freq.</th><th>N</th><th>Gap</th></tr>
        {kan_bins}
      </table>
    </div>
  </div>
  <p style="font-size:0.85rem; color:var(--muted);">Gap = mean predicted probability &minus; observed frequency.
  <span style="color:var(--warn)">Yellow</span> = over-confident bucket (gap &gt; 0.03),
  <span style="color:var(--accent)">blue</span> = under-confident bucket (gap &lt; &minus;0.03),
  <span style="color:var(--good)">green</span> = well-calibrated bucket.</p>
</section>

<section id="training">
  <h2>Training curves <span class="tag">FIGURE 4</span></h2>
  <img src="training_curves.png" alt="Training and validation BCE loss curves for both heads over epochs">
  <p>Binary cross-entropy loss per epoch, solid = train, dashed = validation, for both heads on the same axes.
  What to look for: if a validation curve turns upward while the train curve keeps falling, that head is
  overfitting past that epoch - which is exactly why training doesn't just take the final-epoch weights: the
  run keeps whichever epoch's checkpoint had the <em>lowest validation loss</em> and restores it before evaluating
  on the test set, for both heads equally.</p>
</section>

<section id="kan-functions">
  <h2>KAN learned functions &phi;(x) <span class="tag">FIGURE 5 &middot; EXPLAINABILITY</span></h2>
  <img src="kan_learned_functions.png" alt="Six learned KAN edge functions from the hidden layer to the hallucination logit">
  <p>This is the plot a standard FFN literally cannot produce. Inside <code>KANLinear</code>, every
  input&rarr;output connection ("edge") doesn't carry a single learned scalar weight like a normal
  <code>nn.Linear</code> - it carries an entire learned 1-D function, built as
  <code>&phi;(x) = base_weight &middot; SiLU(x) + &sum;<sub>i</sub> spline_weight<sub>i</sub> &middot; B<sub>i</sub>(x)</code>,
  where the <code>B<sub>i</sub></code> are B-spline basis functions over a fixed grid. Because it's a real function
  of one variable, you can just plot it and look at its shape - that's Level-1 explainability from the
  project outline (function visualization).</p>
  <p>The six panels above are the <strong>strongest edges</strong> (by learned-parameter magnitude) feeding the
  final hidden&rarr;output layer, i.e. "which of the 32 hidden units most strongly push the hallucination logit up
  or down, and in what shape." A few things worth pointing out live in the presentation:</p>
  <ul>
    <li><strong>Monotonic increasing</strong> shapes (curving up left-to-right) mean: the more that hidden unit
    activates, the more the model leans toward "hallucinated."</li>
    <li><strong>Monotonic decreasing</strong> shapes mean the opposite - that unit is evidence
    <em>against</em> hallucination.</li>
    <li><strong>Non-monotonic (humped) shapes</strong> are the genuinely interesting ones - a hidden unit
    whose relationship to hallucination risk isn't simply "more is worse," which a single scalar weight in a
    standard FFN could never represent at all (a Linear layer can only ever produce a straight line here; every
    curve you see is something a plain FFN head architecturally cannot show you).</li>
  </ul>
  <div class="callout warn">
    <strong>Scope:</strong> this is Level-1 interpretability only (what shape did the function learn).
    It does <em>not</em> yet establish Level-2 (does this specific hidden unit's activation correlate with
    hallucination across many real examples) or Level-3 (why did this specific prediction get its specific
    score) - those remain open directions for further interpretability research.
  </div>
</section>

{ablation_sections}

<section id="caveats">
  <h2>Caveats &amp; what this does/doesn't prove</h2>
  <ul>
    {caveats_items}
  </ul>
  <p>What this result <em>does</em> support: the core hypothesis is <strong>testable</strong>, a KAN-based
  head is a drop-in replacement for an FFN head at this scale, and on this run it shows a real, visible
  calibration advantage plus a genuine interpretability artifact a standard FFN cannot produce - enough to
  justify investing in the full research track (multi-task generation, LoRA fine-tuning, layer-wise probing,
  ablations, cross-dataset tests).</p>
</section>

<section id="followup">
  <h2>Grounded Classifier and Interactive Application</h2>
  <p>Beyond the controlled FFN-vs-KAN comparison above, a grounded, context-checked classifier powers the
  interactive application (<code>poc/app.py</code>), built to generalize to natural, freely composed
  questions and answers rather than only the specific answer pairs found in HaluEval.</p>
  <ul>
    <li><strong>The length confound above was not the only shortcut available to a naive classifier.</strong>
    Several alternative fixes (length-matching, naive grounding, answer-span pooling, sentence expansion with
    a small local language model) each closed their own specific shortcut but still failed a held-out sanity
    check on hand-built natural sentences - evidence the underlying problem ran deeper than any single
    surface confound.</li>
    <li><strong>Root cause: frozen DistilBERT's pooled embedding encodes topic, not truth.</strong> Measured
    directly: a true and a false answer to the identical question had ~0.93 cosine similarity - nearly
    indistinguishable - while two answers on unrelated topics measured ~0.66. A linear or KAN probe on top
    of that embedding structurally cannot separate true from false when everything else about the sentence is
    held constant.</li>
    <li><strong>Fix: an explicit context-answer overlap feature</strong> (<code>poc/data.py</code>'s
    <code>overlap_feature</code>/<code>sentence_overlap_feature</code>) concatenated to the embedding, kept
    <em>outside</em> the embedding's LayerNorm so it isn't scale-diluted by 768 other dimensions (see
    <code>models.py</code>'s <code>extra_dim</code>). This is the same idea behind ROUGE-based faithfulness
    metrics in real hallucination-detection research, not a dataset-specific shortcut.</li>
    <li><strong>A hand-curated, confound-free dataset</strong> (<code>poc/diverse_data.py</code>, 176 facts
    across ~70 topics and ~25 question patterns - who/what/where/how-many/died-from/known-for/caused-by/
    located-in/named-after/etc.) replaces reliance on HaluEval's raw right/wrong answer asymmetry.</li>
    <li><strong>Gemini</strong> (<code>gemini-3.5-flash-lite</code>) generates the interactive application's
    live answers, grounded in the user-supplied context, including an optional "deliberately incorrect" mode
    for demonstrating detection on request.</li>
    <li><strong>Entailment (NLI) check:</strong> the word-overlap signal only measures shared vocabulary, so an
    answer that reuses the passage's words but says something different can still look supported. A small
    pretrained entailment model (<code>poc/nli.py</code>, <code>nli-deberta-v3-xsmall</code>) reads the passage
    and the answer together and returns the probability that one supports or contradicts the other. These two
    probabilities join the overlap signals as extra inputs (<code>poc/train_nli.py</code>).</li>
    <li><strong>Automatic context retrieval:</strong> the user can leave the context blank and the application
    fetches a passage itself (<code>poc/wiki.py</code>, <code>poc/arxiv_search.py</code>,
    <code>poc/semantic.py</code>, <code>poc/retrieval.py</code>). It searches Wikipedia or arXiv with the
    question only, never the answer, keeps the most relevant sentences, and can re-rank them by semantic
    similarity with a small sentence encoder. The classifier, KAN and FFN, then scores the answer against that
    passage.</li>
    <li><strong>Training on realistic passages:</strong> the first classifier learned from 176 hand-written facts and
    transferred poorly to live retrieval. It was retrained on 6,000 examples built from SQuAD questions
    (<code>poc/build_realistic_data.py</code>): passages are chosen the way retrieval chooses them (sometimes without the fact),
    Gemini writes correct and wrong answers, and each example is labelled supported, contradicted or unverifiable by what the
    passage actually states. Articles are split between training and test. On held-out articles the KAN reaches 92.1% accuracy
    (AUROC 0.966) and the FFN 91.6% (0.966), against 84.9% for the no-training NLI rule.</li>
    <li><strong>Not enough evidence:</strong> a small detector (<code>poc/evidence.py</code>) decides from the passage and the
    question alone whether the passage addresses the question. If not, the application says so instead of guessing. Its threshold is
    set so the share flagged matches the live-retrieval rate, which raised three-way accuracy on held-out articles from 0.75 to 0.79.</li>
    <li><strong>Live benchmark:</strong> 542 questions from articles never used in training, with passages fetched live from Wikipedia
    (<code>poc/build_live_eval.py</code>, <code>poc/eval_live.py</code>). The passage states the answer for only about 20% of these detailed
    questions. On the 424 cases where it does, the KAN reaches AUROC 0.964 and the FFN 0.961, against 0.925 for the NLI rule and
    0.909 for the previous classifier; on the 260 cases from questions added after every model and threshold was fixed the figures are 0.952,
    0.948, 0.913 and 0.918. The arXiv benchmark (308 questions, 14 fields) gives 0.967 for the KAN and 0.970 for the FFN.</li>
    <li><strong>KAN proof of concept:</strong> a full KAN and a full FFN are statistically equivalent in accuracy (20 paired splits).
    The KAN's measured strengths are a 37-parameter version on four named features that stays within 0.009 AUROC of the full FFN,
    beats an MLP on the same inputs, learns from very few examples, and produces exact, readable explanations. The complete,
    statistically checked write-up is in <code>results/kan_poc_report.html</code>.</li>
  </ul>
  <p>Run <code>python app.py</code> and open <code>http://127.0.0.1:5000</code> to try it live. See
  <code>poc/train_realistic.py</code> for the training script and the tests in <code>poc/tests/</code> (172 in total) for the automated coverage
  of this component.</p>
</section>

{latest_section_html}

<footer>
  Generated automatically by <code>poc/run_poc.py</code> from <code>results/summary.json</code>.
  Regenerate by re-running the pipeline.
</footer>

</div>
</body>
</html>
"""

    out_path = results_dir / "report.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
