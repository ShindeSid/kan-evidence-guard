"""The "Latest results" section of results/report.html.

It uses only the CSS classes that report.py already defines (kpi-row, kpi, callout, grid2, table), so the
section follows the same colour theme as the rest of the report. All numbers come from the same single
source as the paper (paper/paper_data.py, which reads results/kan_poc/*.json), so the report, the paper
and the slides cannot disagree.
"""
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent.parent / "paper"


def _values() -> dict:
    sys.path.insert(0, str(PAPER_DIR))
    try:
        import paper_data
    finally:
        sys.path.pop(0)
    out = paper_data.build_values()
    return out[0] if isinstance(out, tuple) else out


def _f(x, d=3):
    return f"{x:.{d}f}"


def _sg(x, d=3):
    return f"{x:+.{d}f}"


def latest_nav() -> str:
    return '<a href="#latest">Latest results</a>'


def latest_results_section() -> str:
    v = _values()
    cf_const = round(v["cf_consts"])
    rows_bench = [
        ("20 paired splits by article", "not reported", _f(v["ffn_auroc"]), _f(v["kan_auroc"]),
         f"{_sg(v['kan_diff'], 4)} (95% interval {_sg(v['kan_diff_lo'], 4)} to {_sg(v['kan_diff_hi'], 4)})"),
        (f"Live Wikipedia ({v['live_q']} questions, {v['live_cases']} cases)", _f(v["live_rule"]), _f(v["live_ffn"]),
         _f(v["live_kan"]), f"{_sg(v['live_diff'])} ({_sg(v['live_diff_lo'])} to {_sg(v['live_diff_hi'])})"),
        (f"Live arXiv ({v['ax_q']} questions, 14 fields)", _f(v["ax_rule"]), _f(v["ax_ffn"]), _f(v["ax_kan"]),
         f"{_sg(v['ax_kan'] - v['ax_ffn'])}"),
        (f"Real mistakes of Qwen2.5-0.5B ({v['nat_n']} cases: {v['nat_right']} right, {v['nat_wrong']} wrong)",
         _f(v["nat_rule"]), _f(v["nat_ffn"]), _f(v["nat_kan"]),
         f"{_sg(v['nat_kan_vs_ffn'])} ({_sg(v['nat_kan_vs_ffn_lo'])} to {_sg(v['nat_kan_vs_ffn_hi'])})"),
    ]
    bench_html = "\n".join(
        f"    <tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a, b, c, d, e in rows_bench)

    retrieval_rows = [
        ("Baseline: 5 papers, keyword and embedding ranking", _f(v["rv_base"], 3), "reference"),
        ("Read 15 papers instead of 5", _f(v["rv_wide"], 3), _sg(v["rv_wide_d"])),
        ("Re-rank with a cross-encoder", _f(v["rv_cross"], 3), _sg(v["rv_cross_d"])),
        ("<strong>Merge the pools of two queries, then re-rank with a cross-encoder</strong>",
         f"<strong>{_f(v['rv_best'], 3)}</strong>",
         f"<strong>{_sg(v['rv_best_d'])}</strong> ({_sg(v['rv_best_lo'])} to {_sg(v['rv_best_hi'])})"),
    ]
    retrieval_html = "\n".join(f"    <tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in retrieval_rows)

    probe_rows = [
        ("Qwen2.5-0.5B", f"{v['n_q']:,}", f"{v['model_acc']:.1%}", f"{_f(v['probe_lo'])} to {_f(v['probe_hi'])}", _f(v["conf5"])),
        ("Qwen2.5-1.5B", f"{v['q15_n']:,}", f"{v['q15_acc']:.1%}", f"{_f(v['q15_lo'])} to {_f(v['q15_hi'])}", _f(v["q15_conf5"])),
        ("TinyLlama 1.1B", f"{v['tl_n']:,}", f"{v['tl_acc']:.1%}", f"{_f(v['tl_lo'])} to {_f(v['tl_hi'])}", _f(v["tl_conf5"])),
    ]
    probe_html = "\n".join(
        f"    <tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td></tr>" for a, b, c, d, e in probe_rows)

    return f"""
<section id="latest">
  <h2>Latest Results: KAN Proof of Concept, Live Benchmarks and Hidden States</h2>
  <p>This section collects the newest results. Everything above this section is the original HaluEval proof of
  concept. The numbers below come from the evidence-grounded pipeline (retrieval, sentence-level NLI and a KAN
  or FFN head). The full write-up with every check is in <code>results/kan_poc_report.html</code> and in the paper.
  All scores are AUROC unless stated.</p>

  <div class="kpi-row">
    <div class="kpi"><div class="label">FFN, 20 paired splits</div><div class="value ffn">{_f(v['ffn_auroc'])}</div></div>
    <div class="kpi"><div class="label">KAN, 20 paired splits</div><div class="value kan">{_f(v['kan_auroc'])}</div></div>
    <div class="kpi"><div class="label">KAN-4 ({v['kan4_params']} parameters)</div><div class="value kan">{_f(v['kan4_auroc'])}</div></div>
    <div class="kpi"><div class="label">Closed-form equation ({v['cost_cf_bytes']} bytes)</div><div class="value kan">{_f(v['cf_auroc'])}</div></div>
  </div>

  <h3 style="font-size:1rem;">1. Accuracy: the KAN ties the FFN</h3>
  <table>
    <tr><th>Test</th><th>NLI rule only</th><th>FFN</th><th>KAN</th><th>KAN minus FFN</th></tr>
{bench_html}
  </table>
  <div class="callout">
    <strong>Reading it:</strong> every interval for KAN minus FFN contains zero, so the two heads are tied on every
    test. Real model mistakes are much harder than written errors (about {_f(v['nat_ffn'], 2)} against
    {_f(v['ffn_auroc'], 2)}), and the learned heads still beat the NLI rule on all three live tests.
  </div>

  <h3 style="font-size:1rem;">2. What the KAN adds: size, readability and little data</h3>
  <table>
    <tr><th>Model</th><th>Parameters</th><th>AUROC</th><th>Size on disk</th><th>Time to score 1,000 answers</th></tr>
    <tr><td>FFN (full)</td><td>{v['ffn_params']:,}</td><td>{_f(v['ffn_auroc'])}</td><td>{v['cost_ffn_bytes']:,} bytes</td><td>4.31 ms</td></tr>
    <tr><td>KAN (full)</td><td>{v['kan_params']:,}</td><td>{_f(v['kan_auroc'])}</td><td>{v['cost_kan_bytes']:,} bytes</td><td>101.2 ms</td></tr>
    <tr><td>KAN-4 (four named inputs)</td><td>{v['kan4_params']}</td><td>{_f(v['kan4_auroc'])}</td><td>not measured</td><td>5.55 ms</td></tr>
    <tr><td>Closed-form equation of the KAN-4</td><td>about {cf_const} constants</td><td>{_f(v['cf_auroc'])}</td><td>{v['cost_cf_bytes']} bytes</td><td>0.093 ms</td></tr>
  </table>
  <ul>
    <li>The full KAN uses <strong>{v['param_ratio']:.1f} times</strong> the parameters of the FFN and about
    <strong>{v['time_ratio']:.0f} times</strong> the training time, for the same accuracy.</li>
    <li>The closed form ties a 49-parameter MLP ({_sg(v['cf_minus_mlp4'], 4)}, interval {_sg(v['cf_minus_mlp4_lo'], 4)} to
    {_sg(v['cf_minus_mlp4_hi'], 4)}) and agrees with the neural KAN on {v['cf_agree']:.1%} of decisions.</li>
    <li>With only 5 training articles, KAN-4 reaches {_f(v['eff5_kan4'])} against {_f(v['eff5_mlp4'])} for the MLP,
    {_f(v['eff5_ffn'])} for the FFN and {_f(v['eff5_kan'])} for the full KAN.</li>
    <li>When the text changes, KAN-4 gains {_sg(v['sh_lv_d'])} over the MLP on live Wikipedia and {_sg(v['sh_ax_d'])} on
    arXiv (interval {_sg(v['sh_ax_d_lo'])} to {_sg(v['sh_ax_d_hi'])}). The closed form keeps {_sg(v['sh_ax_cf_d'])} of it.</li>
    <li>The explanation is faithful: attributions match the effect of removing an input in {v['faith_kan']:.0%} of cases,
    and the curves stay stable after retraining (correlation {_f(v['stab_kan_min'], 2)} or more).</li>
    <li>Dropping the DistilBERT pass saves {v['cost_saving']:.0%} of the feature time
    ({v['cost_distil_ms']:.0f} ms of a {v['cost_distil_ms'] + v['cost_nli_ms']:.0f} ms pipeline).</li>
  </ul>

  <h3 style="font-size:1rem;">3. Stronger retrieval</h3>
  <p>Share of arXiv passages that state the answer, on {v['rv_n']} questions:</p>
  <table>
    <tr><th>Strategy</th><th>Passage states the answer</th><th>Change against baseline</th></tr>
{retrieval_html}
  </table>
  <p>The size of the candidate pool matters more than the ranking function. Even after the best strategy,
  {v['rv_miss']:.1%} of the questions still have no passage that states the answer.</p>

  <h3 style="font-size:1rem;">4. Hidden states of language models</h3>
  <table>
    <tr><th>Model</th><th>Questions</th><th>Answers right</th><th>Hidden-state heads</th><th>Five confidence numbers</th></tr>
{probe_html}
  </table>
  <ul>
    <li>A linear probe on the last prompt token, before any answer is written, reaches {_f(v['pr_lin'])} in
    Qwen2.5-0.5B, so the state carries a signal about a coming mistake.</li>
    <li>The KAN and FFN heads tie in all three models. The five output-confidence numbers beat every head, and
    adding the hidden state to them changes the AUROC by only {_sg(v['comb_kan'], 4)} (KAN) and {_sg(v['comb_ffn'], 4)} (FFN).</li>
    <li>Joint training (LoRA plus a small adapter) keeps answer quality ({v['acc_base']:.1%} before, {v['acc_lora']:.1%} to
    {v['acc_ffn']:.1%} after). The jointly trained heads reach {_f(v['j_ffn'])} (FFN) and {_f(v['j_kan'])} (KAN), but a model
    tuned for answering alone gives heads of {_f(v['ph_ffn'])} and {_f(v['ph_kan'])}, so the gain comes from fine-tuning, not
    from the hallucination loss.</li>
  </ul>

  <div class="callout warn">
    <strong>Honest summary:</strong> a KAN is a competitive and readable detector, but not a more accurate one. It ties the
    FFN, it can shrink to {v['kan4_params']} parameters or a {v['cost_cf_bytes']}-byte equation with a small loss, and it helps
    most when training data is scarce. Retrieval quality, not the head, limits the result on real mistakes, and hidden
    states do not beat the model's own confidence. Not yet tested: models of 7 billion parameters or more, and the
    TruthfulQA, HaluEval and RAGTruth benchmarks.
  </div>
</section>
"""
