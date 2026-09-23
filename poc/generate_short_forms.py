"""One-time data augmentation: use Gemini to produce genuine SHORT-PHRASE answer variants (e.g. "Paris"
instead of "Paris is the capital of France.") for every fact in diverse_data.py.

Why: the classifier was only ever trained on full-sentence answers (see diverse_data.wrap), so a live
test found that bare short answers like "two" or "aplastic anemia" -- even when word-for-word correct
-- scored as confidently hallucinated, because that input shape never appeared in training. Mixing in
real short-form variants (chosen at random, independent of the label, same as the WRAPPERS mechanism)
teaches the model that short answers can be truthful or false too, instead of only ever seeing short
answers in one class.

Caches to data/short_forms.json, keyed "{index}_true" / "{index}_false", checkpointed every batch so an
interrupted run resumes cleanly.
"""
import json
import logging
import re
import time

from config import DATA_DIR
from diverse_data import FACTS, SANITY_FACTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CACHE_PATH = DATA_DIR / "short_forms.json"
BATCH_SIZE = 20
GEMINI_MODEL = "gemini-3.5-flash-lite"

_client = None


def get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client()
    return _client


def _build_prompt(batch: list) -> str:
    lines = [
        "For each numbered item below, you are given a QUESTION and a FULL-SENTENCE ANSWER. Produce a "
        "SHORT answer version (2-6 words, no ending period, just the key fact/entity/phrase a person "
        "would type as a terse answer) that preserves the exact same factual content as the full "
        "sentence -- do not correct, hedge, or change the fact, even if the full-sentence answer is "
        "false; your job is only to shorten it.\n"
        "Respond with ONLY a JSON array of strings, in the same order as the items, one short answer "
        "per item, nothing else -- no markdown, no explanation.\n"
    ]
    for i, (question, full_answer) in enumerate(batch):
        lines.append(f"{i + 1}. Question: {question} Full answer: {full_answer}")
    return "\n".join(lines)


def _parse_json_array(text: str, expected_len: int) -> list:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(json)?", "", text).rstrip("`").strip()
    arr = json.loads(text)
    if not isinstance(arr, list) or len(arr) != expected_len:
        raise ValueError(f"Expected a JSON array of {expected_len} strings, got: {text[:200]}")
    return [str(x).strip() for x in arr]


def build_short_forms_cache(all_facts: list):
    cache = json.loads(CACHE_PATH.read_text()) if CACHE_PATH.exists() else {}
    client = get_client()

    # Flatten to (key, question, full_answer) items not already cached.
    pending = []
    for idx, (_topic, _context, question, true_fact, false_fact) in enumerate(all_facts):
        for suffix, fact in (("true", true_fact), ("false", false_fact)):
            key = f"{idx}_{suffix}"
            if key not in cache:
                pending.append((key, question, fact))

    logger.info("%d/%d short-form items already cached, %d pending", len(cache), len(all_facts) * 2, len(pending))

    for i in range(0, len(pending), BATCH_SIZE):
        batch = pending[i : i + BATCH_SIZE]
        prompt = _build_prompt([(q, f) for _key, q, f in batch])
        t0 = time.time()
        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        try:
            shorts = _parse_json_array(resp.text, len(batch))
        except Exception as e:
            logger.warning("  batch %d-%d failed to parse (%s), skipping this batch", i, i + len(batch), e)
            continue
        for (key, _q, _f), short in zip(batch, shorts):
            cache[key] = short
        CACHE_PATH.write_text(json.dumps(cache, indent=2))
        logger.info("  batch %d-%d done (%.1fs), %d/%d total cached", i, i + len(batch), time.time() - t0,
                    len(cache), len(all_facts) * 2)

    CACHE_PATH.write_text(json.dumps(cache, indent=2))
    logger.info("Done. %d short-form entries cached in %s", len(cache), CACHE_PATH)
    return cache


if __name__ == "__main__":
    build_short_forms_cache(FACTS + SANITY_FACTS)
