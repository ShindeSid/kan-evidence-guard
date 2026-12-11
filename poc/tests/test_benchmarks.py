import json

import numpy as np
import pandas as pd
import pytest

import build_arxiv_eval
import build_live_eval


def test_bootstrap_gives_intervals_and_paired_differences():
    from eval_live import bootstrap
    rng = np.random.default_rng(0)
    qid = np.repeat(np.arange(60), 2)
    y = np.tile([0.0, 1.0], 60)
    good = np.clip(y * 0.8 + rng.normal(0.1, 0.1, len(y)), 0, 1)       # separates the classes
    noise = rng.uniform(0, 1, len(y))                                    # does not
    out = bootstrap(qid, y, {"ref": good, "noise": noise}, "ref", n_boot=200)
    assert out["ref"]["auroc"] > 0.95 and out["noise"]["auroc"] < 0.75
    lo, hi = out["ref"]["auroc_ci"]
    assert lo <= out["ref"]["auroc"] <= hi
    assert out["noise"]["auroc_diff_vs_ref"]["mean"] < -0.2
    assert "auroc_diff_vs_ref" not in out["ref"]


def test_bootstrap_resamples_whole_questions():
    from eval_live import bootstrap
    qid = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    s = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6])
    out = bootstrap(qid, y, {"a": s, "b": 1 - s}, "a", n_boot=50)
    assert out["a"]["auroc"] == 1.0 and out["b"]["auroc"] == 0.0


def _fake_squad(path, n_titles=3, per=6):
    rows = []
    for t in range(n_titles):
        for i in range(per):
            rows.append({"title": f"Article_{t}", "question": f"What was the number {i} thing in article {t} about history?",
                         "answers": {"text": np.array([f"thing {i}"]), "answer_start": np.array([0])}})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path)


def test_live_benchmark_extension_never_touches_existing_questions(tmp_path, monkeypatch):
    out = tmp_path / "live_eval"
    out.mkdir()
    _fake_squad(tmp_path / "squad" / "validation-00000-of-00001.parquet")
    originals = [{"id": 0, "question": "What was the number 0 thing in article 0 about history?", "gold": "thing 0", "title": "Article_0"}]
    qfile = out / "questions.json"
    qfile.write_text(json.dumps(originals))
    monkeypatch.setattr(build_live_eval, "DATA_DIR", tmp_path)
    monkeypatch.setattr(build_live_eval, "QUESTIONS", qfile)
    build_live_eval.extend(n_total=10, per_title_cap=4)
    qs = json.loads(qfile.read_text())
    assert qs[0]["question"] == originals[0]["question"] and qs[0]["batch"] == "original"
    assert len(qs) == 10 and all(q["batch"] == "extension" for q in qs[1:])
    assert len({q["question"] for q in qs}) == 10                        # no duplicates
    assert [q["id"] for q in qs] == list(range(10))
    for title in {q["title"] for q in qs}:
        assert sum(q["title"] == title for q in qs) <= 4                 # per-article cap respected


def test_live_sample_refuses_to_overwrite_an_existing_benchmark(tmp_path, monkeypatch):
    qfile = tmp_path / "questions.json"
    qfile.write_text(json.dumps([{"id": 0, "question": "keep me"}]))
    monkeypatch.setattr(build_live_eval, "QUESTIONS", qfile)
    build_live_eval.sample()
    assert json.loads(qfile.read_text())[0]["question"] == "keep me"


def test_arxiv_paper_id_ignores_version_suffix():
    assert build_arxiv_eval._paper_id("http://arxiv.org/abs/2404.19756v2") == "2404.19756"
    assert build_arxiv_eval._paper_id("http://arxiv.org/abs/cond-mat/0601001v1") == "cond-mat/0601001"


def test_arxiv_prompt_numbers_every_abstract():
    prompt = build_arxiv_eval._prompt([{"summary": "First abstract."}, {"summary": "Second abstract."}])
    assert "1. First abstract." in prompt and "2. Second abstract." in prompt
    assert "gold" in prompt and "false_short" in prompt
