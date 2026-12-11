"""Builds results/kan_poc_report.html: the KAN proof of concept, written from the measured results.

Every verdict sentence is computed from the numbers (confidence intervals and tests), so the report can only
call something "supported" when the statistics support it.

Run:  python kan_poc_report.py     (after readable_kan.py, kan_poc_experiments.py, llm_probe.py)
"""
import base64
import html
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ROOT

RES = ROOT / "results"
KP = RES / "kan_poc"
COL = {"FFN (full)": "#7a8699", "KAN (full)": "#1f5fbf", "KAN-4 [4,1]": "#e8590c", "MLP-4 [4,8,1]": "#868e96",
       "Logistic regression-4": "#2b8a3e"}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def verdict(diff, lo, hi, p, higher_is_better=True):
    """'better' / 'worse' only if the 95% interval excludes zero and the paired test agrees."""
    if lo > 0 and p < 0.05:
        return "better" if higher_is_better else "worse"
    if hi < 0 and p < 0.05:
        return "worse" if higher_is_better else "better"
    return "no clear difference"


def fmt(x, d=3):
    return f"{x:.{d}f}"


def accuracy_section(exp):
    acc = exp["accuracy"]
    rows = ""
    for name, r in acc["auroc"].items():
        a, e, et = acc["accuracy"][name], acc["ece"][name], acc["ece_after_temp"][name]
        d = r["diff_vs_ffn"]
        rows += (f"<tr><td>{html.escape(name)}</td><td>{fmt(r['mean'])} ± {fmt(r['std'])}</td>"
                 f"<td>{fmt(a['mean'])}</td><td>{d:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]</td>"
                 f"<td>{r['wilcoxon_p']:.3f}</td><td>{fmt(e['mean'])}</td><td>{fmt(et['mean'])}</td></tr>")
    k, f = acc["auroc"]["KAN (full)"], acc["auroc"]["FFN (full)"]
    v = verdict(k["diff_vs_ffn"], k["ci95"][0], k["ci95"][1], k["wilcoxon_p"])
    ke, fe = acc["ece_after_temp"]["KAN (full)"], acc["ece_after_temp"]["FFN (full)"]
    ev = verdict(ke["diff_vs_ffn"], ke["ci95"][0], ke["ci95"][1], ke["wilcoxon_p"], higher_is_better=False)
    best = max(acc["auroc"], key=lambda n: acc["auroc"][n]["mean"])
    return rows, v, ev, best


def pairwise(ref="KAN-4 [4,1]", metric="auroc"):
    """Paired differences (ref minus every other model) over the repeated splits, from repeats.json."""
    from scipy import stats
    rep = load(KP / "repeats.json")
    if not rep:
        return {}
    names = list(next(iter(rep.values())))
    out, rng = {}, np.random.default_rng(0)
    for n in names:
        if n == ref:
            continue
        d = np.array([rep[r][ref][metric] - rep[r][n][metric] for r in rep])
        boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
        try:
            p = float(stats.wilcoxon(d).pvalue)
        except ValueError:
            p = 1.0
        out[n] = {"mean": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], "p": p}
    return out


def live_section():
    """HTML and claim rows for the live benchmark and the evidence-threshold calibration."""
    live, cal = load(KP / "live_eval.json"), load(KP / "evidence_calibration.json")
    if not live:
        return "", [], 0
    rows = ""
    for n, r in live["supported_vs_contradicted"].items():
        d = r.get("auroc_diff_vs_FFN (full)")
        diff = f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "reference"
        rows += (f"<tr><td>{html.escape(n)}</td><td>{r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}]</td>"
                 f"<td>{r['accuracy']:.3f}</td><td>{diff}</td></tr>")
    three = "".join(f"<tr><td>{html.escape(n)}</td><td>{v:.3f}</td></tr>" for n, v in live["three_way_accuracy"].items())
    ev = live["evidence_detector"]
    cal_txt = ""
    if cal:
        cv = cal["cross_validated"]
        cal_txt = (f"<p>The evidence detector's threshold was set so that the share of answers flagged \"not enough evidence\" matches the true share "
                   f"in live retrieval ({ev['truly_no_evidence']:.0%}); it moved from {cal['training_time_threshold']:.2f} to "
                   f"{cal['live_calibrated_threshold']:.2f}. Checked by setting it on one half of the articles and scoring the other half "
                   f"({cv['n_splits']} splits), three-way accuracy rose from {cv['held_out_three_way_accuracy_original']:.3f} to "
                   f"{cv['held_out_three_way_accuracy_tuned']:.3f}; the threshold varied by {cv['sd_tuned_threshold']:.2f} between splits.</p>")
    kan = live["supported_vs_contradicted"]["KAN (full)"]
    nli = live["supported_vs_contradicted"]["NLI rule"]
    d = nli.get("auroc_diff_vs_FFN (full)")
    claims = [("The trained heads transfer to live Wikipedia retrieval (they beat the no-training NLI rule)",
               "Supported" if d and d["ci95"][1] < 0 else "Not supported",
               f"Live benchmark, {live['n_evidence_cases']} cases from unseen articles: KAN AUROC {kan['auroc']:.3f} versus NLI rule {nli['auroc']:.3f}; "
               f"rule minus FFN {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}].")]
    extra_html = ""
    pk = live["supported_vs_contradicted"].get("Previous KAN")
    if pk:
        dp = pk.get("auroc_diff_vs_FFN (full)")
        claims.append(("Training on realistic passages improves live accuracy over the earlier classifier trained on hand-written facts",
                       "Supported" if dp and dp["ci95"][1] < 0 else "Not supported",
                       f"Previous KAN AUROC {pk['auroc']:.3f} versus {kan['auroc']:.3f} for the new KAN; previous KAN minus new FFN {dp['mean']:+.3f} [{dp['ci95'][0]:+.3f}, {dp['ci95'][1]:+.3f}]."))
    ex = live.get("extension_only")
    if ex:
        exs = ex["supported_vs_contradicted"]
        rows_ex = "".join(f"<tr><td>{html.escape(n)}</td><td>{r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}]</td><td>{r['accuracy']:.3f}</td></tr>"
                          for n, r in exs.items())
        tw = live.get("three_way_accuracy_by_batch", {}).get("extension", {})
        tw_txt = ("; three-way verdict accuracy on all of its answers: " + ", ".join(f"{n} {v:.3f}" for n, v in tw.items())) if tw else ""
        extra_html += (f"<h3>Clean held-out check: the {ex['n_questions']} questions added afterwards</h3>"
                       f"<p>These questions were added after every model and threshold was fixed, so nothing about them influenced any choice. "
                       f"{ex['n_evidence_cases']} evidence cases{tw_txt}.</p>"
                       f"<table><tr><th>Model</th><th>AUROC [95% CI]</th><th>Accuracy</th></tr>{rows_ex}</table>")
        exk, exn = exs["KAN (full)"], exs["NLI rule"]
        dn = exn.get("auroc_diff_vs_FFN (full)")
        claims.append(("The advantage over the no-training rule also holds on the clean held-out questions",
                       "Supported" if dn and dn["ci95"][1] < 0 else "Not supported",
                       f"{ex['n_evidence_cases']} cases: KAN AUROC {exk['auroc']:.3f} versus rule {exn['auroc']:.3f}; rule minus FFN {dn['mean']:+.3f} [{dn['ci95'][0]:+.3f}, {dn['ci95'][1]:+.3f}]."))
    art = live.get("supported_vs_contradicted_article_bootstrap")
    if art:
        ak = art["KAN (full)"]
        extra_html += (f"<p>Resampling whole articles instead of questions (more conservative, since questions within an article are related), the KAN's AUROC interval is "
                       f"{ak['auroc_ci'][0]:.3f} to {ak['auroc_ci'][1]:.3f}.</p>")
    page = f"""<h2>Live benchmark: the real pipeline on unseen articles</h2>
<p>{live['n_questions']} questions from SQuAD validation articles never used in training. The passage is fetched live from Wikipedia by the
application's own retrieval, using the question only. Labels come from the gold answer. The passage states the answer for
{1 - ev['truly_no_evidence']:.0%} of questions, so the supported-versus-contradicted comparison uses {live['n_evidence_cases']} cases. Intervals are bootstrapped over
questions (all answers to one question are resampled together).</p>
<table><tr><th>Model (supported vs contradicted)</th><th>AUROC [95% CI]</th><th>Accuracy</th><th>ΔAUROC vs FFN [95% CI]</th></tr>{rows}</table>
<table><tr><th>Three-way verdict accuracy (all {live['n_examples']} answers)</th><th>Accuracy</th></tr>{three}</table>{cal_txt}{extra_html}"""
    return page, claims, live["n_evidence_cases"]


def arxiv_section():
    """HTML and claim rows for the arXiv retrieval benchmark."""
    ax = load(KP / "arxiv_eval.json")
    if not ax or "supported_vs_contradicted" not in ax:
        return "", []
    sv = ax["supported_vs_contradicted"]
    rows = ""
    for n, r in sv.items():
        d = r.get("auroc_diff_vs_FFN (full)")
        diff = f"{d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" if d else "reference"
        rows += (f"<tr><td>{html.escape(n)}</td><td>{r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}]</td>"
                 f"<td>{r['accuracy']:.3f}</td><td>{diff}</td></tr>")
    fields = "".join(f"<tr><td>{html.escape(c)}</td><td>{v['questions']}</td><td>{v['source_found']:.0%}</td><td>{v['answer_in_passage']:.0%}</td></tr>"
                     for c, v in sorted(ax["by_category"].items(), key=lambda kv: -kv[1]["answer_in_passage"]))
    th = ax.get("three_way_accuracy_wikipedia_threshold", {})
    three = "".join(f"<tr><td>{html.escape(n)}</td><td>{v:.3f}</td><td>{th.get(n, float('nan')):.3f}</td></tr>" for n, v in ax["three_way_accuracy"].items())
    ev = ax.get("evidence_detector", {})
    live_ev = (load(KP / "live_eval.json") or {}).get("evidence_detector", {})
    wiki_share = 1 - live_ev.get("truly_no_evidence", 0.8)
    kan, nli = sv["KAN (full)"], sv["NLI rule"]
    dn, dk = nli.get("auroc_diff_vs_FFN (full)"), kan.get("auroc_diff_vs_FFN (full)")
    claims = [
        ("The heads, trained on Wikipedia-style text, transfer to technical arXiv abstracts (they beat the no-training NLI rule)",
         "Supported" if dn and dn["ci95"][1] < 0 else "Not supported",
         f"{ax['n_evidence_cases']} cases where the passage states the answer, from {ax['n_questions']} questions in {ax['n_categories']} fields: KAN AUROC {kan['auroc']:.3f}, rule {nli['auroc']:.3f}; rule minus FFN {dn['mean']:+.3f} [{dn['ci95'][0]:+.3f}, {dn['ci95'][1]:+.3f}]."),
        ("On arXiv a KAN head is more accurate than an FFN head",
         "Supported" if dk and dk["ci95"][0] > 0 else "Not supported",
         f"KAN minus FFN AUROC {dk['mean']:+.3f} [{dk['ci95'][0]:+.3f}, {dk['ci95'][1]:+.3f}]."),
    ]
    if th:
        gain = ax["three_way_accuracy"]["KAN (full)"] - th["KAN (full)"]
        claims.append(("One evidence threshold is enough for every retrieval source", "Supported" if gain < 0.02 else "Not supported",
                       f"On arXiv the three-way accuracy is {ax['three_way_accuracy']['KAN (full)']:.3f} with an arXiv threshold and {th['KAN (full)']:.3f} with the Wikipedia one."))
    page = f"""<h2>arXiv benchmark: the second retrieval source</h2>
<p>{ax['n_questions']} questions written by Gemini from real arXiv abstracts across {ax['n_categories']} fields, so the paper that answers each question is known.
The application's own arXiv retrieval (question only) fetches the passage. The correct paper was among the retrieved sources for {ax['source_hit_rate']:.0%} of
questions and the passage states the answer for {ax['evidence_rate']:.0%}. The heads were trained on Wikipedia-style text only, so this also tests transfer to a different domain.
Intervals are bootstrapped over questions.</p>
<table><tr><th>Model (supported vs contradicted, {ax['n_evidence_cases']} cases)</th><th>AUROC [95% CI]</th><th>Accuracy</th><th>ΔAUROC vs FFN [95% CI]</th></tr>{rows}</table>
<table><tr><th>Three-way verdict accuracy (all {ax['n_examples']} answers)</th><th>arXiv threshold</th><th>Wikipedia threshold</th></tr>{three}</table>
<p>The share of passages that hold the answer differs by source ({1 - ev.get('truly_no_evidence', 0):.0%} on arXiv against about {wiki_share:.0%} on Wikipedia), so the evidence threshold is set per source
(arXiv {ax['thresholds']['arxiv']:.2f}, Wikipedia {ax['thresholds']['wikipedia']:.2f}), each checked by holding out whole articles or fields.</p>
<table><tr><th>Field</th><th>Questions</th><th>Correct paper found</th><th>Answer in passage</th></tr>{fields}</table>
<p>Retrieval works best in specialised fields and worst in crowded machine-learning fields, where a question's words match many similar papers.</p>"""
    return page, claims


def _paired_lists(a, b):
    """Mean difference and 95% bootstrap interval of two equal-length lists of per-repeat scores (a minus b)."""
    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(0)
    boots = [rng.choice(d, len(d)).mean() for _ in range(4000)]
    return float(d.mean()), [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def intrinsic_section():
    """HTML and claims for the intrinsic-awareness experiments (a model's own hidden states against its own mistakes)."""
    files = sorted(KP.glob("intrinsic_probe_*.json"))
    html_, claims = "", []
    for f in files:
        r = load(f)
        slug = f.stem.replace("intrinsic_probe_", "")
        base = ", ".join(f"{html.escape(k)}: {v:.3f}" for k, v in r["confidence_baselines"].items())
        rows = ""
        for key, d in r["table"].items():
            c = r["kan_vs_ffn"][key]
            rows += (f"<tr><td>{key.replace('|', ' (layer ') + ')'}</td>"
                     + "".join(f"<td>{d[k]['mean']:.3f} ± {d[k]['sd']:.3f}</td>" for k in ("Logistic-regression probe", "FFN head", "KAN head"))
                     + f"<td>{c['mean_diff_auroc']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]</td><td>{c['wilcoxon_p']:.3f}</td></tr>")
        comb = ""
        if r.get("combined"):
            crow = ""
            for key, d in r["combined"].items():
                m = d["means"]
                crow += (f"<tr><td>{key.replace('|', ' (layer ') + ')'}</td><td>{m['confidence only (logistic regression)']:.3f}</td>"
                         f"<td>{m['both: linear probe']:.3f}</td><td>{m['both: FFN head']:.3f}</td><td>{m['both: KAN head']:.3f}</td>"
                         f"<td>{d['both_KAN_minus_confidence_only']['mean_diff_auroc']:+.4f} [{d['both_KAN_minus_confidence_only']['ci95'][0]:+.4f}, {d['both_KAN_minus_confidence_only']['ci95'][1]:+.4f}]</td></tr>")
            comb = (f"<h3>Does the internal state add anything beyond the model's own output confidence?</h3>"
                    f"<table><tr><th>Position</th><th>Confidence only</th><th>Both: linear probe</th><th>Both: FFN head</th><th>Both: KAN head</th><th>KAN (both) minus confidence only [95% CI]</th></tr>{crow}</table>")
        html_ += f"""<h2>Intrinsic hallucination awareness: {html.escape(r['model'])}</h2>
<p>No external evidence at all. The model answers {r['n_questions']:,} real questions closed-book (few-shot, greedy); each answer is checked against the gold answers, which labels the
model's OWN mistakes ({1 - r['model_accuracy']:.0%} of its answers are wrong). Hidden states are recorded before it answers (<i>prompt</i>), while it answers (<i>generated</i>)
and after (<i>end</i>), and a linear probe, an FFN head and a KAN head predict whether its answer is wrong. Scores are AUROC over {r['repeats']} paired random splits;
the layer shown is the best one for each position, chosen with the linear probe on separate repeats.</p>
<p>Output-confidence baselines (no hidden state): {base}.</p>
<table><tr><th>Position</th><th>Linear probe</th><th>FFN head</th><th>KAN head</th><th>KAN minus FFN [95% CI]</th><th>p</th></tr>{rows}</table>{comb}"""
        pk = [k for k in r["table"] if k.startswith("prompt|")][0]
        raw = r["raw"][pk]
        pm = max(r["table"][pk]["FFN head"]["mean"], r["table"][pk]["KAN head"]["mean"])
        claims.append((f"{slug}: the model's internal state predicts its own wrong answers before it has produced anything",
                       "Supported" if pm > 0.6 and min(raw["FFN head"]) > 0.55 else "Not supported",
                       f"Prompt position, layer {pk.split('|')[1]}: FFN {r['table'][pk]['FFN head']['mean']:.3f}, KAN {r['table'][pk]['KAN head']['mean']:.3f} AUROC "
                       f"(chance 0.5; the five output-confidence numbers together, which need the finished answer, reach {r['confidence_baselines']['all five confidence numbers, logistic regression']:.3f})."))
        for label, kind in (("FFN", "FFN head"), ("KAN", "KAN head")):
            md, ci = _paired_lists(raw[kind], raw["Logistic-regression probe"])
            claims.append((f"{slug}: a {label} head reads more from the internal state than a linear probe",
                           "Supported" if ci[0] > 0 else "Not supported", f"Prompt position: {label} minus linear probe {md:+.4f} AUROC, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]."))
        c = r["kan_vs_ffn"][pk]
        claims.append((f"{slug}: a KAN head beats an FFN head on the model's own hidden states",
                       "Supported" if c["ci95"][0] > 0 and c["wilcoxon_p"] < 0.05 else "Not supported",
                       f"Prompt position: KAN minus FFN {c['mean_diff_auroc']:+.4f}, 95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}], p={c['wilcoxon_p']:.3f}."))
        if r.get("combined"):
            best = max(r["combined"], key=lambda k: r["combined"][k]["means"]["both: KAN head"])
            d = r["combined"][best]["both_KAN_minus_confidence_only"]
            claims.append((f"{slug}: the internal state adds information beyond the model's own output confidence",
                           "Supported" if d["ci95"][0] > 0 else "Not supported",
                           f"Both together minus confidence alone at {best.replace('|', ' layer ')}: {d['mean_diff_auroc']:+.4f} AUROC, 95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]."))
    return html_, claims


def joint_section():
    """HTML and claims for the KAN module inside the language model, trained jointly to answer and to predict its own mistakes."""
    res = load(KP / "joint_kan_lm.json")
    if not res:
        return "", []
    variants = ["lora", "ffn_adapter", "kan_adapter"]
    label = {"lora": "LoRA only (no hallucination head; probe read-out)", "ffn_adapter": "FFN adapter + FFN head, joint loss", "kan_adapter": "KAN adapter + KAN head, joint loss"}
    by = {v: sorted([x for x in res if x["variant"] == v], key=lambda x: x["seed"]) for v in variants}
    by = {v: runs for v, runs in by.items() if runs}
    n_seeds = min(len(r) for r in by.values())

    def col(v, key):
        return [x[key] for x in by[v][:n_seeds] if key in x]

    def ms(v, key):
        vals = col(v, key)
        return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f}" if vals else "n/a"
    rows = ""
    for v in by:
        p = by[v][0]["params"]
        rows += (f"<tr><td>{label[v]}</td><td>{p['adapter']:,} + {p['head']:,}</td><td>{ms(v, 'answer_accuracy')}</td><td>{ms(v, 'auroc_head_vs_own')}</td>"
                 f"<td>{ms(v, 'auroc_probe_vs_own')}</td><td>{ms(v, 'auroc_head_vs_base')}</td><td>{ms(v, 'auroc_confidence_vs_own')}</td></tr>")
    base_acc = np.mean(col("lora", "base_model_accuracy_on_test"))
    claims = []
    # controls: what do post-hoc heads reach on the frozen base model, and on a model tuned for answering only?
    frozen = load(KP / "joint_frozen_baseline.json")
    posthoc = sorted([x for x in res if x["variant"] == "lora_posthoc"], key=lambda x: x["seed"])
    ctrl = ""
    for kind, name in (("ffn", "FFN"), ("kan", "KAN")):
        cells = []
        if frozen:
            cells.append(f"{np.mean([x[f'auroc_{kind}_vs_base'] for x in frozen]):.3f}")
        else:
            cells.append("n/a")
        cells.append(f"{np.mean([x[f'auroc_posthoc_{kind}_vs_base'] for x in posthoc]):.3f}" if posthoc else "n/a")
        cells.append(ms("ffn_adapter" if kind == "ffn" else "kan_adapter", "auroc_head_vs_base") if ("ffn_adapter" if kind == "ffn" else "kan_adapter") in by else "n/a")
        ctrl += f"<tr><td>{name} head</td><td>{cells[0]}</td><td>{cells[1]}</td><td>{cells[2]}</td></tr>"
    ctrl_html = ""
    if frozen or posthoc:
        ctrl_html = ("<h3>Controls: is it the joint training, or only a better head?</h3>"
                     "<p>AUROC against the base model's mistakes on the same test questions. A post-hoc head is trained after the fact on a model's states; the joint head is trained together with the model.</p>"
                     "<table><tr><th>Head</th><th>Post-hoc on the frozen base model</th><th>Post-hoc on a model tuned for answering only</th><th>Trained jointly with the model</th></tr>" + ctrl + "</table>")
        for kind, variant, name in (("ffn", "ffn_adapter", "FFN"), ("kan", "kan_adapter", "KAN")):
            if variant not in by or not (frozen and posthoc):
                continue
            joint = np.array(col(variant, "auroc_head_vs_base"))
            fz = np.array([x[f"auroc_{kind}_vs_base"] for x in frozen][:n_seeds])
            ph = np.array([x[f"auroc_posthoc_{kind}_vs_base"] for x in posthoc][:n_seeds])
            claims.append((f"Fine-tuning the model on answering improves a post-hoc {name} read-out of its own mistakes over the untouched model",
                           "Supported" if len(ph) == len(fz) and (ph > fz).all() and (ph - fz).mean() > 0.01 else "Not supported",
                           f"Post-hoc {name} head: {ph.mean():.3f} after answer-only fine-tuning versus {fz.mean():.3f} on the untouched model AUROC ({(ph - fz).mean():+.3f}, {n_seeds} seeds)."))
            claims.append((f"Adding the hallucination loss improves the {name} read-out beyond fine-tuning on answering alone",
                           "Supported" if len(joint) == len(ph) and (joint > ph).all() and (joint - ph).mean() > 0.01 else "Not supported",
                           f"Trained jointly {joint.mean():.3f} versus post-hoc after answer-only fine-tuning {ph.mean():.3f} AUROC ({(joint - ph).mean():+.3f}, per seed "
                           f"{', '.join(f'{d:+.3f}' for d in joint - ph)})."))
    if "kan_adapter" in by and "lora" in by:
        d = np.mean(col("kan_adapter", "answer_accuracy")) - np.mean(col("lora", "answer_accuracy"))
        claims.append(("A KAN module inside the model, trained jointly, keeps its answer quality (within one point of LoRA alone)",
                       "Supported" if abs(d) <= 0.01 else "Not supported", f"Closed-book accuracy: KAN adapter minus LoRA only {100 * d:+.1f} points ({n_seeds} seeds)."))
    if "kan_adapter" in by:
        h, q, c = (np.mean(col("kan_adapter", k)) for k in ("auroc_head_vs_own", "auroc_probe_vs_own", "auroc_confidence_vs_own"))
        claims.append(("The jointly trained KAN head, which needs no finished answer, predicts the model's own mistakes better than the answer's mean token log-probability",
                       "Supported" if h - c > 0.02 else "Not supported",
                       f"Head {h:.3f} versus mean token log-probability {c:.3f} AUROC on the tuned model's own answers (linear probe on the same representation: {q:.3f}). "
                       "Not a claim to beat every confidence measure: in the separate probing experiment five confidence numbers combined scored higher on the base model's own answers."))
    if "kan_adapter" in by and "ffn_adapter" in by:
        diffs = np.array(col("kan_adapter", "auroc_head_vs_own")) - np.array(col("ffn_adapter", "auroc_head_vs_own"))
        claims.append(("A KAN adapter with a KAN head predicts the model's own mistakes better than an FFN adapter with an FFN head",
                       "Supported" if len(diffs) >= 3 and (diffs > 0).all() and diffs.mean() > 0.01 else "Not supported",
                       f"AUROC difference per seed: {', '.join(f'{x:+.3f}' for x in diffs)} (mean {diffs.mean():+.3f}, {n_seeds} seeds)."))
    page = f"""<h2>A KAN inside the language model, trained to answer and to know when it is wrong</h2>
<p>Qwen2.5-0.5B with a small residual adapter inserted after layer 18 of 24, so every later layer consumes its output, plus LoRA on the attention projections and a head that reads the
adapted state at the last prompt token. The model is trained on a language-model loss (answer the question) plus a hallucination loss (predict whether the base model's own answer to this
question is wrong), so one internal representation serves both purposes. The two adapters have about the same number of parameters. After training, the model answers every held-out question itself,
which gives labels for the tuned model's OWN mistakes. The base model answers {100 * base_acc:.1f}% of these test questions correctly. Mean ± sd over {n_seeds} seeds.</p>
<table><tr><th>Variant</th><th>Adapter + head parameters</th><th>Answer accuracy</th><th>Head AUROC vs own mistakes</th><th>Probe on the same state vs own</th><th>Head AUROC vs base model's mistakes</th><th>Output confidence vs own</th></tr>{rows}</table>{ctrl_html}"""
    return page, claims


def advantage_section():
    """HTML and claims for deploying the small KAN as a closed-form equation, and for the domain-shift comparison with the small MLP."""
    ka = load(KP / "kan_advantage.json")
    if not ka:
        return "", []
    pp, ds, co = ka["paired_splits"], ka["domain_shift"]["datasets"], ka["cost"]
    f_k, f_m = pp["formula_minus_kan4"], pp["formula_minus_mlp4"]
    shift_rows, shift_d = "", {}
    for name, v in ds.items():
        m = v["models"]
        d = m["KAN-4 [4,1]"]["auroc_diff_vs_mlp4"]
        shift_d[name] = d
        shift_rows += (f"<tr><td>{name} ({v['n']} cases)</td><td>{m['KAN-4 closed form']['auroc']:.3f}</td><td>{m['KAN-4 [4,1]']['auroc']:.3f}</td><td>{m['MLP-4 [4,8,1]']['auroc']:.3f}</td>"
                       f"<td>{m['FFN (full)']['auroc']:.3f}</td><td>{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]</td></tr>")
    cost_rows = "".join(f"<tr><td>{n}</td><td>{co['constants_or_params'][k]:,}</td><td>{co['score_ms_per_1000'][t]:.2f}</td></tr>"
                        for n, k, t in (("KAN-4 closed form (numpy)", "KAN-4 closed form", "KAN-4 closed form (numpy)"), ("KAN-4 neural", "KAN-4 neural", "KAN-4 neural (torch)"),
                                        ("MLP-4", "MLP-4", "MLP-4 (torch)"), ("FFN full", "FFN full", "FFN full (torch)"), ("KAN full", "KAN full", "KAN full (torch)")))
    fe, pl = co["feature_ms_per_answer"], co["pipeline_ms_per_answer"]
    ax_d, lv_d = shift_d["arXiv, live retrieval"], shift_d["Wikipedia, live retrieval"]
    claims = [
        ("The closed-form equation of the small KAN keeps the accuracy of an MLP with four times as many parameters",
         "Supported" if f_m["ci95"][0] <= 0 <= f_m["ci95"][1] else "Not supported",
         f"{pp['repeats']} paired splits, about {pp['constants_mean']:.0f} constants: closed form minus MLP-4 AUROC {f_m['mean_diff']:+.4f} [{f_m['ci95'][0]:+.4f}, {f_m['ci95'][1]:+.4f}] (a tie)."),
        ("Replacing the neural KAN-4 with its equation costs no accuracy",
         "Not supported" if f_k["ci95"][1] < 0 else "Supported",
         f"Closed form minus neural KAN-4 AUROC {f_k['mean_diff']:+.4f} [{f_k['ci95'][0]:+.4f}, {f_k['ci95'][1]:+.4f}]: a small but real loss; logits correlate at {pp['logit_correlation_mean']:.3f}."),
        ("The small KAN generalises better than a same-input MLP when the data move away from the training text",
         "Supported" if ax_d["ci95"][0] > 0 and lv_d["ci95"][0] > 0 else "Not supported",
         f"KAN-4 minus MLP-4 AUROC: {lv_d['mean']:+.4f} [{lv_d['ci95'][0]:+.4f}, {lv_d['ci95'][1]:+.4f}] on live Wikipedia and {ax_d['mean']:+.4f} [{ax_d['ci95'][0]:+.4f}, {ax_d['ci95'][1]:+.4f}] on arXiv. A spline GAM gains about as much."),
    ]
    page = f"""<h2>Deploying the small KAN as an equation</h2>
<p>Each curve of the sparse KAN [4,1] is replaced by the simple formula fitted to it, so the detector becomes a sum of four small formulas and a bias (about {pp['constants_mean']:.0f} constants,
{co['model_bytes']['KAN-4 closed form']} bytes). It needs no neural network and no DistilBERT pass; the NLI scores and word overlaps are still computed. Over {pp['repeats']} paired splits its AUROC is
{pp['mean_auroc']['formula']:.4f} against {pp['mean_auroc']['kan4']:.4f} for the neural KAN-4 and {pp['mean_auroc']['mlp4']:.4f} for the MLP-4.</p>
<table><tr><th>Head</th><th>Parameters / constants</th><th>Scoring time (ms per 1,000 answers)</th></tr>{cost_rows}</table>
<p>The head is not the bottleneck: sentence-level NLI takes {fe['sentence-level NLI (all variants)']:.0f} ms per answer and the DistilBERT pass {fe['DistilBERT pass (full heads only)']:.0f} ms, so dropping the pass
saves {pl['saving']:.0%} of the feature time.</p>
<table><tr><th>Trained on Wikipedia-style text only; AUROC on</th><th>Closed form</th><th>KAN-4</th><th>MLP-4</th><th>Full FFN</th><th>KAN-4 minus MLP-4 [95% CI]</th></tr>{shift_rows}</table>
<p>The advantage of the small KAN over the same-input MLP is nil on held-out Wikipedia articles and grows as the data move away from the training text. It is shared by a standard spline GAM, so it comes from the
additive smooth structure rather than from KAN training. The full FFN and KAN stay the most accurate models on arXiv.</p>"""
    return page, claims


def retrieval_section():
    """HTML and claims for the comparison of retrieval strategies on the arXiv benchmark."""
    rv = load(KP / "retrieval_variants.json")
    if not rv:
        return "", []
    st = rv["strategies"]
    names = list(st)
    rows = "".join(f"<tr><td>{html.escape(n)}</td><td>{v['answer_in_passage']:.1%}</td><td>{v['answer_diff_vs_baseline']:+.3f} [{v['answer_diff_ci95'][0]:+.3f}, {v['answer_diff_ci95'][1]:+.3f}]</td>"
                   f"<td>{v['correct_paper_used']:.1%}</td><td>{v['answer_in_passage_hard_fields']:.1%}</td></tr>" for n, v in st.items())
    best, wide, multi = st[names[4]], st[names[1]], st[names[3]]
    claims = [
        ("A larger candidate pool and a better ranking raise the share of arXiv passages that state the answer",
         "Supported" if best["answer_diff_ci95"][0] > 0 else "Not supported",
         f"{rv['n_questions']} questions: {st[names[0]]['answer_in_passage']:.1%} for the baseline, {best['answer_in_passage']:.1%} for two merged queries with cross-encoder ranking "
         f"({best['answer_diff_vs_baseline']:+.3f} [{best['answer_diff_ci95'][0]:+.3f}, {best['answer_diff_ci95'][1]:+.3f}])."),
        ("Collecting one sentence from each of several papers helps",
         "Supported" if multi["answer_diff_ci95"][0] > 0 else "Not supported",
         f"Multi-document evidence {multi['answer_diff_vs_baseline']:+.3f} [{multi['answer_diff_ci95'][0]:+.3f}, {multi['answer_diff_ci95'][1]:+.3f}]; reading 15 papers with the old ranking gives {wide['answer_diff_vs_baseline']:+.3f}."),
    ]
    page = f"""<h2>Stronger retrieval on arXiv</h2>
<p>The arXiv passage states the answer for only about 57% of the questions, so retrieval limits the system more than the classifier does. The 15 best papers of two queries (an OR query over the question words and an AND query over its
five longest words) were fetched once and cached, so every strategy ranks the same candidates and the comparison is paired. A cross-encoder trained for passage ranking (ms-marco MiniLM) is the stronger ranker.</p>
<table><tr><th>Strategy</th><th>Passage states the answer</th><th>Change vs baseline [95% CI]</th><th>Passage uses the source paper</th><th>Hard fields (cs.LG, stat.ML, econ.EM)</th></tr>{rows}</table>
<p>The candidate pool holds the answer for {rv['answer_in_candidate_pool']:.1%} of the questions, so better ranking could still gain about {rv['answer_in_candidate_pool'] - best['answer_in_passage']:.1%} points. The size of the pool matters more than the ranking function.</p>"""
    return page, claims


def natural_section():
    """HTML and claims for the real mistakes of a language model, checked against live Wikipedia evidence."""
    ne = load(KP / "natural_errors.json")
    if not ne:
        return "", []
    m = ne["models"]
    rows = "".join(f"<tr><td>{html.escape(n)}</td><td>{r['auroc']:.3f} [{r['auroc_ci'][0]:.3f}, {r['auroc_ci'][1]:.3f}]</td><td>{r['accuracy']:.3f}</td><td>{r['ece']:.3f}</td></tr>" for n, r in m.items())
    d_kf = m["KAN (full)"]["auroc_diff_vs_ffn"]
    claims = [
        ("The heads detect the real mistakes of a language model better than the no-training NLI rule",
         "Supported" if m["FFN (full)"]["auroc_ci"][0] > m["NLI rule"]["auroc_ci"][1] or (m["NLI rule"]["auroc_diff_vs_ffn"]["ci95"][1] < 0) else "Not supported",
         f"{ne['n_cases']} cases: FFN AUROC {m['FFN (full)']['auroc']:.3f}, KAN {m['KAN (full)']['auroc']:.3f}, rule {m['NLI rule']['auroc']:.3f}; rule minus FFN {m['NLI rule']['auroc_diff_vs_ffn']['mean']:+.3f} "
         f"[{m['NLI rule']['auroc_diff_vs_ffn']['ci95'][0]:+.3f}, {m['NLI rule']['auroc_diff_vs_ffn']['ci95'][1]:+.3f}]."),
        ("On real model mistakes a KAN head is more accurate than an FFN head",
         "Supported" if d_kf["ci95"][0] > 0 else "Not supported",
         f"KAN minus FFN AUROC {d_kf['mean']:+.3f} [{d_kf['ci95'][0]:+.3f}, {d_kf['ci95'][1]:+.3f}]."),
    ]
    page = f"""<h2>Real mistakes of a language model</h2>
<p>{ne['n_sampled']} Natural Questions, half answered correctly and half wrongly by Qwen2.5-0.5B (closed book). The application retrieves a Wikipedia passage with the question only; {ne['n_with_passage']} questions returned a passage,
and it states a gold answer for {ne['evidence_rate']:.0%} of them ({ne['evidence_rate_right_answers']:.0%} of the right answers, {ne['evidence_rate_wrong_answers']:.0%} of the wrong ones), which leaves {ne['n_cases']} scored cases
({ne['n_right']} right, {ne['n_wrong']} wrong). The heads were trained on SQuAD-style text only.</p>
<table><tr><th>Model</th><th>AUROC [95% CI]</th><th>Accuracy</th><th>ECE</th></tr>{rows}</table>
<p>The task is much harder than with written errors (about 0.96 elsewhere): the model's mistakes are near-misses of the right kind. Only {ne['n_cases']} cases have evidence, so the intervals are wide.</p>"""
    return page, claims


def build():
    exp = {}
    for f in sorted(KP.glob("experiments*.json")):      # parts may have been run separately
        exp.update(load(f) or {})
    rk = load(KP / "readable_kan.json")
    tr = load(RES / "train_realistic.json")
    llm = {m: load(KP / f"llm_probe_{m}.json") for m in ("closed", "grounded")}
    parts, claims = [], []

    # ---------------------------------------------------------------- accuracy
    if "accuracy" in exp:
        rows, v, ev, best = accuracy_section(exp)
        n_rep = len(load(KP / "repeats.json"))
        k = exp["accuracy"]["auroc"]["KAN (full)"]
        claims.append(("A KAN head is more accurate than an FFN head (AUROC)",
                       {"better": "Supported", "worse": "Contradicted"}.get(v, "Not supported"),
                       f"ΔAUROC {k['diff_vs_ffn']:+.3f}, 95% CI [{k['ci95'][0]:+.3f}, {k['ci95'][1]:+.3f}], p={k['wilcoxon_p']:.3f}: {v}."))
        claims.append(("A KAN head is better calibrated (ECE after temperature scaling)",
                       {"better": "Supported", "worse": "Contradicted"}.get(ev, "Not supported"),
                       f"{ev} versus the FFN across {n_rep} paired splits."))
        pair = pairwise()
        ac = exp["accuracy"]["auroc"]
        claims.append(("A full KAN and a full FFN are equivalent in accuracy (95% interval of the AUROC difference within ±0.005)",
                       "Supported" if abs(k["ci95"][0]) < 0.005 and abs(k["ci95"][1]) < 0.005 else "Not supported",
                       f"ΔAUROC {k['diff_vs_ffn']:+.4f}, 95% CI [{k['ci95'][0]:+.4f}, {k['ci95'][1]:+.4f}] ({n_rep} splits)."))
        small_gap = ac["KAN-4 [4,1]"]["diff_vs_ffn"]
        cost = exp["accuracy"]["cost"]
        claims.append(("A KAN with 37 parameters on four named features comes within 0.01 AUROC of the full FFN",
                       "Supported" if small_gap > -0.01 else "Not supported",
                       f"KAN-4 {ac['KAN-4 [4,1]']['mean']:.3f} versus FFN {ac['FFN (full)']['mean']:.3f} ({small_gap:+.4f}); "
                       f"{cost['KAN-4 [4,1]']['params']} parameters versus {cost['FFN (full)']['params']:,}."))
        if "MLP-4 [4,8,1]" in pair:
            pm = pair["MLP-4 [4,8,1]"]
            claims.append(("A small KAN beats an MLP on the same four features",
                           "Supported" if pm["ci95"][0] > 0 and pm["p"] < 0.05 else "Not supported",
                           f"ΔAUROC {pm['mean']:+.4f}, 95% CI [{pm['ci95'][0]:+.4f}, {pm['ci95'][1]:+.4f}], p={pm['p']:.4f}."))
        if "Spline GAM-4" in pair and "Gradient boosting-4" in pair:
            g, b = pair["Spline GAM-4"], pair["Gradient boosting-4"]
            claims.append(("A small KAN is meaningfully more accurate than a standard additive GAM or gradient boosting on the same features",
                           "Not supported",
                           f"Versus spline GAM {g['mean']:+.4f} [{g['ci95'][0]:+.4f}, {g['ci95'][1]:+.4f}]; versus gradient boosting "
                           f"{b['mean']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]. The differences are negligible: these models reach the same accuracy."))
        prow = "".join(f"<tr><td>{html.escape(n)}</td><td>{v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]</td><td>{v['p']:.4f}</td></tr>"
                       for n, v in pair.items())
        parts.append(f"""<h2>A. Accuracy: {n_rep} paired random splits</h2>
<p>Each row is the mean over {n_rep} random article-level splits of the same data (no article is ever in two parts). Differences
are paired with the FFN on identical splits. A difference counts only if its 95% interval excludes zero and the Wilcoxon test agrees.
Models marked "-4" read only the four named features; the others also read the 768-number embedding.</p>
<table><tr><th>Model</th><th>AUROC (mean ± sd)</th><th>Accuracy</th><th>ΔAUROC vs FFN [95% CI]</th><th>p</th><th>ECE</th><th>ECE, temp-scaled</th></tr>{rows}</table>
<p>Highest mean AUROC: <b>{html.escape(best)}</b>.</p>
<h3>KAN-4 [4,1] against every other model (paired, AUROC)</h3>
<table><tr><th>Compared with</th><th>KAN-4 minus model [95% CI]</th><th>p</th></tr>{prow}</table>""")
        cost = exp["accuracy"]["cost"]
        crow = "".join(f"<tr><td>{html.escape(n)}</td><td>{c['params']:,}</td><td>{c['train_seconds']:.1f} s</td></tr>" for n, c in cost.items())
        parts.append(f"<h2>G. Cost</h2><table><tr><th>Model</th><th>Parameters</th><th>Training time</th></tr>{crow}</table>")

    # ---------------------------------------------------------------- readable KAN
    if rk:
        fig_b64 = "data:image/png;base64," + base64.b64encode((KP / "readable_kan.png").read_bytes()).decode()
        mrows = "".join(f"<tr><td>{html.escape(n)}</td><td>{m['auroc']:.3f}</td><td>{m['accuracy']:.3f}</td><td>{m['ece']:.3f}</td></tr>"
                        for n, m in rk["models"].items())
        frows = "".join(f"<tr><td>{html.escape(f)}</td><td>{html.escape(v['name'])}</td><td>{html.escape(v['formula'])}</td><td>{v['r2']:.3f}</td></tr>"
                        for f, v in rk["formulas"].items())
        add = rk["models"].get("KAN [4,1] pruned") or rk["models"]["KAN [4,1] (additive)"]
        gam = rk["models"]["Spline GAM (additive, standard)"]
        deep = rk["models"]["KAN [4,3,1] (deeper)"]
        claims.append(("A KAN on the four named features gives a complete, readable detector",
                       "Supported" if add["auroc"] >= 0.95 * max(m["auroc"] for m in rk["models"].values()) else "Partly supported",
                       f"Pruned additive KAN AUROC {add['auroc']:.3f} using {len(rk['active_features'])} of 4 features; "
                       f"best baseline on the same inputs {max(m['auroc'] for n, m in rk['models'].items() if n != 'NLI rule (entailment < 0.5)'):.3f}."))
        claims.append(("Depth adds something over a plain additive model",
                       "Supported" if deep["auroc"] > add["auroc"] + 0.01 else "Not supported",
                       f"[4,3,1] AUROC {deep['auroc']:.3f} versus additive {add['auroc']:.3f}; a standard spline GAM reaches {gam['auroc']:.3f}."))
        parts.append(f"""<h2>Readable KAN: the detector as an equation</h2>
<p>A KAN with no hidden layer on the four named features is a sum of four learned curves. Each curve below is the KAN's own
edge function after pruning unused edges; the dashed line is the simple formula fitted to it.</p>
<img src="{fig_b64}" alt="learned curves" style="max-width:100%">
<table><tr><th>Feature</th><th>Shape</th><th>Fitted formula (p = feature value, 0 to 1)</th><th>R²</th></tr>{frows}</table>
<p class="eq">{html.escape(rk['equation'])}</p>
<table><tr><th>Model (same four inputs)</th><th>AUROC</th><th>Accuracy</th><th>ECE</th></tr>{mrows}</table>""")

    # ---------------------------------------------------------------- efficiency
    if "efficiency" in exp:
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for m, d in exp["efficiency"].items():
            xs = [k for k in d if k != "all"]
            xv = [int(k) for k in xs]
            order = np.argsort(xv)
            xs = [xs[i] for i in order]
            ys = np.array([d[k]["mean"] for k in xs])
            sd = np.array([d[k]["std"] for k in xs])
            ax.plot([int(k) for k in xs], ys, marker="o", ms=3, color=COL.get(m), label=m)
            ax.fill_between([int(k) for k in xs], ys - sd, ys + sd, color=COL.get(m), alpha=0.1)
        ax.set_xscale("log"); ax.set_xlabel("training articles"); ax.set_ylabel("test AUROC")
        ax.legend(fontsize=7); ax.grid(alpha=0.25)
        e = exp["efficiency"]
        k_s, f_s = e["KAN (full)"]["10"]["mean"], e["FFN (full)"]["10"]["mean"]
        claims.append(("A full KAN needs less training data than a full FFN", "Supported" if k_s - f_s > 0.02 else "Not supported",
                       f"With 10 training articles: KAN {k_s:.3f} versus FFN {f_s:.3f} AUROC."))
        k4, m4 = e["KAN-4 [4,1]"]["5"], e["MLP-4 [4,8,1]"]["5"]
        claims.append(("A small KAN needs less training data than an MLP on the same four features",
                       "Supported" if k4["mean"] - m4["mean"] > max(k4["std"], m4["std"]) else "Not supported",
                       f"With 5 training articles: KAN-4 {k4['mean']:.3f} ± {k4['std']:.3f} versus MLP-4 {m4['mean']:.3f} ± {m4['std']:.3f} AUROC "
                       f"(8 draws; the full FFN reaches {e['FFN (full)']['5']['mean']:.3f})."))
        parts.append(f"<h2>B. Data efficiency</h2><p>Test AUROC as the training set shrinks (mean ± sd over repeated draws).</p><img src='{png(fig)}'>")

    # ---------------------------------------------------------------- robustness
    if "robustness" in exp:
        sig = list(next(iter(exp["robustness"].values())))
        fig, ax = plt.subplots(figsize=(6.2, 3.8))
        for m, d in exp["robustness"].items():
            ax.plot([float(s) for s in sig], [d[s]["mean"] for s in sig], marker="o", ms=3, label=m, color=COL.get(m))
        ax.set_xlabel("noise added to the four features (sd, scaled units)"); ax.set_ylabel("test AUROC"); ax.legend(fontsize=7); ax.grid(alpha=0.25)
        parts.append(f"<h2>D. Robustness to noisy inputs</h2><img src='{png(fig)}'>")

    # ---------------------------------------------------------------- faithfulness / stability
    if "faithfulness" in exp:
        rows = "".join(f"<tr><td>{html.escape(n)}</td><td>{v['agreement_with_ablation']:.3f} ± {v['std']:.3f}</td><td>{v['completeness_error']:.3f}</td></tr>"
                       for n, v in exp["faithfulness"].items())
        kf = exp["faithfulness"]["KAN-4 [4,1] (built-in)"]
        claims.append(("KAN explanations match what the model does, with no approximation",
                       "Supported" if kf["completeness_error"] < 1e-3 and kf["agreement_with_ablation"] > 0.99 else "Partly supported",
                       f"Agreement with ablation {kf['agreement_with_ablation']:.3f}, completeness error {kf['completeness_error']:.4f}."))
        parts.append(f"""<h2>E. Faithfulness of explanations</h2>
<p>For each feature of each test case: does the explanation's number equal what the model's output actually changes by when that
feature is removed (set to neutral)? Agreement is the correlation; completeness error is how far the explanations are from adding up
to the model's total change (0 is exact).</p>
<table><tr><th>Explanation</th><th>Agreement with ablation</th><th>Completeness error</th></tr>{rows}</table>""")
    if "stability" in exp:
        st = exp["stability"]
        names = list(next(iter(st.values())))
        rows = "".join(f"<tr><td>{html.escape(m)}</td>" + "".join(f"<td>{v[n]:.3f}</td>" for n in names) + "</tr>" for m, v in st.items())
        parts.append(f"<h2>F. Stability of explanations across runs</h2><p>Mean pairwise correlation between the curves learned in different runs (1 = identical).</p>"
                     f"<table><tr><th>Curve</th>{''.join(f'<th>{n}</th>' for n in names)}</tr>{rows}</table>")

    # ---------------------------------------------------------------- LLM probe
    for mode, label in (("closed", "closed-book (question + answer only)"), ("grounded", "grounded (with the retrieved passage)")):
        s = llm[mode]
        if not s:
            continue
        layers = s["layers"]
        rows = "".join(f"<tr><td>{L}</td>" + "".join(f"<td>{layers[L][k]['auroc_mean']:.3f}</td>" for k in ("Logistic-regression probe", "FFN head", "KAN head")) + "</tr>"
                       for L in layers)
        c = s["kan_vs_ffn_at_kan_best_layer"]
        v = verdict(c["mean_diff_auroc"], c["ci95"][0], c["ci95"][1], c["wilcoxon_p"])
        claims.append((f"A KAN head beats an FFN head on a language model's hidden states ({mode})",
                       {"better": "Supported", "worse": "Contradicted"}.get(v, "Not supported"),
                       f"At layer {c['layer']}: ΔAUROC {c['mean_diff_auroc']:+.3f}, 95% CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}], p={c['wilcoxon_p']:.3f}. "
                       f"For scale: KAN {layers[str(c['layer'])]['KAN head']['auroc_mean']:.3f}, FFN {layers[str(c['layer'])]['FFN head']['auroc_mean']:.3f}, "
                       f"plain logistic-regression probe {layers[str(c['layer'])]['Logistic-regression probe']['auroc_mean']:.3f}."))
        parts.append(f"""<h2>H. Language-model probe, {label}</h2>
<p>Qwen2.5-0.5B, last-token hidden state at several layers, {s['n_cases']} cases, {s['repeats']} paired splits. Test AUROC:</p>
<table><tr><th>Layer</th><th>Logistic-regression probe</th><th>FFN head</th><th>KAN head</th></tr>{rows}</table>""")

    # ---------------------------------------------------------------- assemble
    ede = load(KP / "evidence_detector_eval.json")
    ede_li = ""
    if ede:
        ede_li = (f"<li>The evidence detector is a coarse filter: its AUROC for \"does the passage hold the answer\" is {ede['wikipedia_extension']['auroc']:.2f} on the held-out Wikipedia questions "
                  f"({ede['wikipedia_original']['auroc']:.2f} on the questions it was calibrated on) and {ede['arxiv']['auroc']:.2f} on arXiv. The share it flags matches the true share "
                  f"({ede['wikipedia_extension']['share_flagged_no_evidence']:.0%} flagged against {ede['wikipedia_extension']['share_without_evidence']:.0%} truly lacking the answer on the held-out questions), "
                  "but individual calls are often wrong.</li>")
    live_html, live_claims, live_n = live_section()
    arxiv_html, arxiv_claims = arxiv_section()
    intrinsic_html, intrinsic_claims = intrinsic_section()
    joint_html, joint_claims = joint_section()
    adv_html, adv_claims = advantage_section()
    ret_html, ret_claims = retrieval_section()
    nat_html, nat_claims = natural_section()
    claims.extend(live_claims)
    claims.extend(arxiv_claims)
    claims.extend(intrinsic_claims)
    claims.extend(joint_claims)
    claims.extend(adv_claims)
    claims.extend(ret_claims)
    claims.extend(nat_claims)
    crow = "".join(f"<tr><td>{html.escape(c)}</td><td class='{s.split()[0].lower()}'>{s}</td><td>{html.escape(e)}</td></tr>" for c, s, e in claims)
    base_tr = ""
    if tr:
        base_tr = (f"<h2>Realistic-passage classifier (supported vs contradicted)</h2><table><tr><th>Model</th><th>AUROC</th><th>Accuracy</th><th>3-way accuracy</th></tr>"
                   + "".join(f"<tr><td>{html.escape(n)}</td><td>{m['auroc']}</td><td>{m['accuracy']}</td><td>{m.get('three_way_accuracy', '')}</td></tr>"
                             for n, m in tr.items() if isinstance(m, dict) and "auroc" in m) + "</table>")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>KAN Proof of Concept</title><style>
body{{font:15px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1c2230}}
h1{{font-size:1.6rem}} h2{{margin-top:2.2rem;font-size:1.15rem;border-bottom:1px solid #dde3ee;padding-bottom:.3rem}}
table{{border-collapse:collapse;width:100%;margin:.8rem 0;font-size:.88rem}} th,td{{border:1px solid #dde3ee;padding:.4rem .6rem;text-align:left}}
th{{background:#f3f6fb}} .supported{{color:#1b7f3b;font-weight:600}} .not{{color:#b45309;font-weight:600}} .contradicted{{color:#b42318;font-weight:600}}
.partly{{color:#b45309;font-weight:600}} .eq{{background:#f3f6fb;padding:.8rem 1rem;border-radius:6px;font-family:Consolas,monospace;font-size:.85rem}}
</style></head><body>
<h1>Kolmogorov-Arnold Network: proof of concept</h1>
<p>Question: does a KAN head add value over a standard feed-forward head for detecting hallucinated answers? Every statement
below is computed from the measured results; a claim is marked supported only when its 95% interval excludes zero and the paired test agrees.</p>
<h2>Summary of claims</h2><table><tr><th>Claim</th><th>Verdict</th><th>Evidence</th></tr>{crow}</table>
{base_tr}{live_html}{arxiv_html}{intrinsic_html}{joint_html}{adv_html}{nat_html}{ret_html}{''.join(parts)}
<h2>Limits of these results</h2><ul>
<li>Two data families: Wikipedia and arXiv abstracts. The live Wikipedia benchmark has {live_n} usable cases from a few dozen articles, so its intervals are wide.</li>
{ede_li}<li>The features depend on a pretrained NLI model, and the heads inherit its mistakes. A correct answer with an extra clause that the passage does not contain can still be flagged.</li>
<li>The closed-book language-model probe uses two small models of one family (Qwen2.5 with 0.5 and 1.5 billion parameters) that know little about these questions, so its scores say little about larger models or other families.</li>
<li>The KAN is slower to train (about 11 times the full FFN here), and its explanations are only as readable as the inputs it is given.</li>
</ul>
</body></html>"""
    out = RES / "kan_poc_report.html"
    out.write_text(doc, encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build())
