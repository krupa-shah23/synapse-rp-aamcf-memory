"""Build the LoCoMo inputs for the three LLM labels. No model is called.
Run from packages/aamcf-data:
    uv run python scripts/llm_labels/build_locomo_inputs.py
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from aamcf_data.labels.overlap import content_tokens

TURNS = Path("data/annotation/locomo_full.json")
QA = Path("data/locomo/locomo_qa.parquet")
MANIFEST = Path("../../subset_manifest.csv")
OUT = Path("data/llm/locomo")
CONTEXT_TURNS = 4
MAX_CANDIDATES = 5
COMMON = ["sample_id", "conversation_id", "session_id", "speaker", "text", "context"]
# Dropped (on top of LRE's articles) only when ranking semantic candidates. Entries
# are in normalized form: lowercase, no punctuation ("don't" -> "dont").
STOPWORDS = set("""
i me my we our you your he him his she her hers it its they them their
this that these those who whom which what
am is are was were be been being do does did doing have has had having
and but or nor if so as than then because while
of at by for with about into to from in on out up down off over under
not no yes just very too also only own same such
can will would could should may might must
there here when where why how all any both each some more most other
im ive ill id youre youve its hes shes were weve theyre dont didnt doesnt cant isnt wasnt thats
""".split())


def load_turn_rows() -> list[dict]:
    """One row per turn, in subset_manifest.csv order."""
    turns = {}
    for conv in json.loads(TURNS.read_text(encoding="utf-8"))["conversations"]:
        for session in conv["sessions"]:
            history = []
            for t in session["turns"]:
                text = t["text"]
                if t.get("image_caption"):
                    text += f" [image: {t['image_caption']}]"
                turns[t["sample_id"]] = {
                    "sample_id": t["sample_id"],
                    "conversation_id": t["conversation_id"],
                    "session_id": t["session_id"],
                    "speaker": t["speaker_id"],
                    "text": text,
                    "context": history[-CONTEXT_TURNS:],
                }
                history.append({"speaker": t["speaker_id"], "text": text})
    with MANIFEST.open(encoding="utf-8") as f:
        ids = [r["sample_id"] for r in csv.DictReader(f) if r["dataset"] == "locomo"]
    assert len(ids) == len(set(ids)) == 5882, f"manifest: {len(ids)} rows, {len(set(ids))} unique"
    assert set(ids) == set(turns), "manifest and locomo_full.json sample_ids differ"
    return [turns[i] for i in ids]


def ranking_tokens(text: str) -> set[str]:
    return content_tokens(text) - STOPWORDS


def add_candidates(rows: list[dict]) -> list[dict]:
    """Up to 5 same-conversation answers by stopword-free answer-side recall (> 0), category 5 excluded."""
    qa = pd.read_parquet(QA)
    qa = qa[qa["category"] != 5]
    answers = {}
    for r in qa.itertuples():
        tokens = ranking_tokens(r.answer_text)
        if tokens:
            answers.setdefault(r.conversation_id, []).append((r.question_id, r.answer_text, tokens))
    out = []
    for row in rows:
        turn = ranking_tokens(row["text"])
        scored = [(len(turn & tok) / len(tok), qid, ans) for qid, ans, tok in answers[row["conversation_id"]]]
        top = sorted((s for s in scored if s[0] > 0), key=lambda s: -s[0])[:MAX_CANDIDATES]
        out.append({**row, "candidate_answers": [{"question_id": q, "answer": a} for _, q, a in top]})
    return out


def write(name: str, rows: list[dict]) -> None:
    assert len(rows) == 5882 and len({r["sample_id"] for r in rows}) == 5882
    path = OUT / f"{name}_input.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"\n{path}: {len(rows)} rows")
    for i in (2, 100, 3000):
        print(json.dumps(rows[i], ensure_ascii=False))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_turn_rows()  # built from the turns file only: no QA has been read
    for name in ("future_reuse", "teacher_assisted"):
        write(name, rows)
        # An answer string can occur naturally in dialogue, so check structure, not substrings:
        # only the common fields, identical to what the turns file alone produces.
        saved = [json.loads(l) for l in (OUT / f"{name}_input.jsonl").read_text(encoding="utf-8").split("\n") if l]
        assert all(list(r) == COMMON for r in saved) and saved == load_turn_rows()
    semantic = add_candidates(rows)
    write("semantic", semantic)
    counts = pd.Series([len(r["candidate_answers"]) for r in semantic]).value_counts().sort_index()
    print("\nsemantic candidates per row:", counts.to_dict())
    n = [len(r["candidate_answers"]) for r in semantic]
    print(f"turns with 5: {n.count(5)} | 1-4: {sum(0 < c < 5 for c in n)} | 0: {n.count(0)}")
    convs = json.loads(TURNS.read_text(encoding="utf-8"))["conversations"]
    print("turns with image caption added:", sum(bool(t.get("image_caption")) for c in convs for s in c["sessions"] for t in s["turns"]))
    order = None
    for name in ("semantic", "future_reuse", "teacher_assisted"):
        path = OUT / f"{name}_input.jsonl"
        ids = [json.loads(l)["sample_id"] for l in path.read_text(encoding="utf-8").split(chr(10)) if l]
        assert len(ids) == len(set(ids)) == 5882 and ids == (order or ids), name
        order = ids
        print(path.name, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
