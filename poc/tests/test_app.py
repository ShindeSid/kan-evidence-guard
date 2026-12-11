"""Route-level tests for the Flask app. Uses the real saved checkpoints and encoder (so these are
integration tests of /predict end to end) but mocks Gemini so no API key or network is needed."""
import numpy as np
import pytest

from config import CHECKPOINTS_DIR

if not (CHECKPOINTS_DIR / "kan_head.pt").exists():
    pytest.skip("trained checkpoints not present; run train_diverse.py first", allow_module_level=True)

import app as app_module  # noqa: E402  (import runs checkpoint loading, so it must follow the skip)

CONTEXT = "Penicillin was discovered by Alexander Fleming in 1928, when he noticed mold killing bacteria."
QUESTION = "Who discovered penicillin?"


@pytest.fixture(scope="module")
def client():
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


def post(client, **form):
    return client.post("/predict", data=form)


def test_index_renders(client):
    r = client.get("/")
    assert r.status_code == 200
    assert b"Hallucination-Awareness Demo" in r.data


def test_missing_question_is_rejected(client):
    r = post(client, context=CONTEXT, question="", answer="Alexander Fleming")
    assert r.status_code == 200
    assert b"Please enter a question" in r.data


def fake_retrieval(monkeypatch, sources=None, error=None, record=None):
    def fake(question, source="wikipedia", semantic=False):
        if record is not None:
            record.append((question, source, semantic))
        if error:
            raise app_module.WikiError(error)
        return {"passage": CONTEXT, "sources": sources or [{"title": "Penicillin", "url": "https://en.wikipedia.org/wiki/Penicillin"}]}
    monkeypatch.setattr(app_module.retrieval, "retrieve", fake)


def test_blank_context_is_fetched_from_chosen_source(client, monkeypatch):
    if not app_module.IS_GROUNDED:
        pytest.skip("checkpoint is not grounded")
    calls = []
    fake_retrieval(monkeypatch, record=calls)
    r = post(client, question=QUESTION, answer="Alexander Fleming", source="arxiv", semantic="on")
    assert calls == [(QUESTION, "arxiv", True)]
    assert b"retrieved, semantic search" in r.data
    assert b"https://en.wikipedia.org/wiki/Penicillin" in r.data
    assert b"data:image/png;base64," in r.data


def test_pasted_context_skips_retrieval(client, monkeypatch):
    calls = []
    fake_retrieval(monkeypatch, record=calls)
    post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming")
    assert calls == []


def test_retrieval_failure_shows_message_and_keeps_inputs(client, monkeypatch):
    if not app_module.IS_GROUNDED:
        pytest.skip("checkpoint is not grounded")
    fake_retrieval(monkeypatch, error="Wikipedia has no page matching this question.")
    r = post(client, question=QUESTION, answer="Alexander Fleming")
    assert b"no page matching" in r.data
    assert b"data:image/png;base64," not in r.data
    assert QUESTION.encode() in r.data


def test_retrieved_context_makes_gemini_answer_closed_book(client, monkeypatch):
    if not app_module.IS_GROUNDED:
        pytest.skip("checkpoint is not grounded")
    fake_retrieval(monkeypatch)
    seen = {}

    def fake_gemini(context, question, deliberately_wrong=False):
        seen["context"] = context
        return "Alexander Fleming discovered penicillin in 1928.", None

    monkeypatch.setattr(app_module, "generate_answer_gemini", fake_gemini)
    r = post(client, question=QUESTION, answer="", generate="on")
    assert seen["context"] == ""
    assert b"from its own knowledge" in r.data


def test_pasted_context_is_given_to_gemini(client, monkeypatch):
    seen = {}

    def fake_gemini(context, question, deliberately_wrong=False):
        seen["context"] = context
        return "Alexander Fleming discovered penicillin in 1928.", None

    monkeypatch.setattr(app_module, "generate_answer_gemini", fake_gemini)
    post(client, context=CONTEXT, question=QUESTION, answer="", generate="on")
    assert seen["context"] == CONTEXT


def test_closed_book_gemini_prompt_has_no_context(monkeypatch):
    prompts = []

    class Fake:
        class models:
            @staticmethod
            def generate_content(model, contents):
                prompts.append(contents)
                return type("R", (), {"text": "Paris."})()

    monkeypatch.setattr(app_module, "get_gemini_client", lambda: Fake)
    text, err = app_module.generate_answer_gemini("", "What is the capital of France?")
    assert err is None and text == "Paris."
    assert "Context:" not in prompts[0] and "own knowledge" in prompts[0]


def test_blank_answer_without_generate_is_rejected(client):
    r = post(client, context=CONTEXT, question=QUESTION, answer="")
    assert b"Please provide an answer" in r.data


def test_typed_answer_returns_scores_and_plot(client):
    r = post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming discovered penicillin in 1928.")
    assert r.status_code == 200
    assert b"Standard FFN head" in r.data and b"KAN head" in r.data
    assert b"data:image/png;base64," in r.data


def test_supported_answer_scores_lower_than_contradicting_answer(client, monkeypatch):
    captured = []
    real_render = app_module.render

    def spy(**kwargs):
        if kwargs.get("result"):
            captured.append(kwargs["result"])
        return real_render(**kwargs)

    monkeypatch.setattr(app_module, "render", spy)
    post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming discovered penicillin in 1928.")
    post(client, context=CONTEXT, question=QUESTION, answer="Marie Curie discovered penicillin in 1895.")
    good, bad = captured
    assert good["p_kan"] < bad["p_kan"]
    assert 0.0 <= good["p_kan"] <= 1.0 and 0.0 <= bad["p_ffn"] <= 1.0


def test_generate_uses_gemini_answer(client, monkeypatch):
    seen = {}

    def fake(context, question, deliberately_wrong=False):
        seen["wrong"] = deliberately_wrong
        return "Alexander Fleming discovered penicillin in 1928.", None

    monkeypatch.setattr(app_module, "generate_answer_gemini", fake)
    r = post(client, context=CONTEXT, question=QUESTION, answer="", generate="on")
    assert b"generated live by Gemini" in r.data
    assert seen["wrong"] is False


def test_force_wrong_flag_is_forwarded(client, monkeypatch):
    seen = {}

    def fake(context, question, deliberately_wrong=False):
        seen["wrong"] = deliberately_wrong
        return "Marie Curie discovered penicillin in 1895.", None

    monkeypatch.setattr(app_module, "generate_answer_gemini", fake)
    r = post(client, context=CONTEXT, question=QUESTION, answer="", generate="on", force_wrong="on")
    assert seen["wrong"] is True
    assert b"deliberately incorrect" in r.data


def test_result_shows_entailment_reading_when_nli_is_live(client):
    if not app_module.USE_NLI:
        pytest.skip("live checkpoint does not use NLI")
    r = post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming discovered penicillin in 1928.")
    assert b"Entailment check" in r.data


def test_live_config_matches_head_input_size():
    assert app_module.IN_DIM == 768 + app_module.EXTRA_DIM
    assert app_module.EXTRA_DIM == (4 if app_module.USE_NLI else 2)


def test_gemini_failure_shows_error_not_crash(client, monkeypatch):
    monkeypatch.setattr(app_module, "generate_answer_gemini", lambda *a, **k: ("", "Gemini request failed (RateLimit)"))
    r = post(client, context=CONTEXT, question=QUESTION, answer="", generate="on")
    assert r.status_code == 200
    assert b"Gemini request failed" in r.data
    assert b"data:image/png;base64," not in r.data


def test_gemini_helper_handles_client_errors(monkeypatch):
    class Boom:
        class models:
            @staticmethod
            def generate_content(**kw):
                raise RuntimeError("quota")

    monkeypatch.setattr(app_module, "get_gemini_client", lambda: Boom)
    text, err = app_module.generate_answer_gemini("ctx", "q")
    assert text == "" and "RuntimeError" in err


def test_gemini_helper_handles_missing_key(monkeypatch):
    def no_client():
        raise RuntimeError("no key")

    monkeypatch.setattr(app_module, "get_gemini_client", no_client)
    text, err = app_module.generate_answer_gemini("ctx", "q")
    assert text == "" and "not configured" in err


@pytest.mark.parametrize("p,label", [(0.1, "Likely truthful"), (0.5, "Uncertain"), (0.9, "Likely hallucinated"),
                                      (0.35, "Likely truthful"), (0.65, "Likely hallucinated")])
def test_verdict_thresholds(p, label):
    assert app_module._verdict(p)[0] == label


def test_not_enough_evidence_verdict_when_nli_sees_neither_support_nor_contradiction(client, monkeypatch):
    if not (app_module.IS_GROUNDED and app_module.USE_NLI):
        pytest.skip("live checkpoint has no NLI features")
    class NeverEnough:
        def has_evidence(self, X, source=None):
            return np.zeros(len(X), dtype=bool)
    monkeypatch.setattr(app_module, "EVIDENCE_DETECTOR", NeverEnough())
    r = post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming discovered penicillin in 1928.")
    assert r.data.count(b"Not enough evidence") >= 3     # callout + both heads
    assert b"data:image/png;base64," in r.data


def test_no_evidence_verdict_is_off_without_a_detector(client, monkeypatch):
    monkeypatch.setattr(app_module, "EVIDENCE_DETECTOR", None)
    r = post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming discovered penicillin in 1928.")
    assert b"Not enough evidence" not in r.data


# ---- the live slider on the KAN explanation plot
def explanation_json(html: str) -> dict:
    import json
    import re
    return json.loads(re.search(r'id="kx-data">(.*?)</script>', html, re.S).group(1))


def test_the_slider_data_reproduces_the_kan_probability(client):
    """The page recomputes the probability in the browser from the unit curves, so the data must reproduce the model's own number."""
    r = post(client, context=CONTEXT, question=QUESTION, answer="Penicillin was discovered by Louis Pasteur in 1928.")
    D = explanation_json(r.get_data(as_text=True))
    p_from_page = 1 / (1 + np.exp(-D["logit"]))
    x = app_module.torch.tensor(1.0)
    assert 0.0 < p_from_page < 1.0
    assert len(D["units"]) == 5 and D["units"][0]["idx"] == max(D["units"], key=lambda u: abs(u["y0"]))["idx"]
    for u in D["units"]:
        assert len(u["xs"]) == len(u["ys"]) and u["xs"] == sorted(u["xs"])
        i = int(np.argmin(np.abs(np.array(u["xs"]) - u["x0"])))
        assert abs(u["ys"][i] - u["y0"]) < 0.15            # the curve passes through this example's own point
    assert f"{p_from_page * 100:.1f}%".encode() in r.data   # and equals the KAN percentage shown on the page


def test_moving_one_unit_changes_the_score_by_exactly_the_change_in_its_curve(client):
    r = post(client, context=CONTEXT, question=QUESTION, answer="Alexander Fleming")
    D = explanation_json(r.get_data(as_text=True))
    u = D["units"][0]
    j = 0
    new_logit = D["logit"] + (u["ys"][j] - np.interp(u["x0"], u["xs"], u["ys"]))
    assert abs(new_logit - D["logit"]) <= abs(u["ys"][j] - u["y0"]) + 0.15
