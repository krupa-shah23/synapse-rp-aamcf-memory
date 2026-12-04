"""Build the LongMemEval (25-question subset) inputs for the three LLM labels,
in the LoCoMo row format, plus turn-level gold labels. No model is called.
Run from packages/aamcf-data:
    uv run python scripts/llm_labels/build_lme_inputs.py
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

SUBSET = Path("data/annotation/longmemeval_subset_25.json")
GOLD = Path("data/annotation/longmemeval_subset_25_gold.json")
SESSION_LABELS = Path("data/annotation/longmemeval_subset_25_labels.json")
RAW = Path("data/longmemeval/longmemeval_s_cleaned.json")
MANIFEST = Path("../../subset_manifest.csv")
OUT = Path("data/llm/longmemeval")
CONTEXT_TURNS = 4
MAX_CHARS = 1500
COMMON = ["sample_id", "conversation_id", "session_id", "speaker", "text", "context", "truncated"]
NAMES = ("semantic", "future_reuse", "teacher_assisted")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_turn_rows() -> tuple[list[dict], dict]:
    """Rows in manifest order, plus sample_id -> (question_id, session, turn)."""
    rows, where = {}, {}
    for q in read_json(SUBSET)["questions"]:
        for session in q["sessions"]:
            history = []  # (turn dict, was it cut)
            for t in session["turns"]:
                text, cut = t["text"][:MAX_CHARS], len(t["text"]) > MAX_CHARS
                context = history[-CONTEXT_TURNS:]
                rows[t["sample_id"]] = {
                    "sample_id": t["sample_id"],
                    "conversation_id": q["question_id"],
                    "session_id": session["session_id"],
                    "speaker": t["speaker_id"],
                    "text": text,
                    "context": [c for c, _ in context],
                    "truncated": cut or any(c for _, c in context),
                }
                where[t["sample_id"]] = (q["question_id"], session, t)
                history.append(({"speaker": t["speaker_id"], "text": text}, cut))
    with MANIFEST.open(encoding="utf-8") as f:
        ids = [r["sample_id"] for r in csv.DictReader(f) if r["dataset"] == "longmemeval_s"]
    assert len(ids) == len(set(ids)) == 12220, f"manifest: {len(ids)} rows, {len(set(ids))} unique"
    assert set(ids) == set(rows), "manifest and subset sample_ids differ"
    return [rows[i] for i in ids], where


def add_candidates(rows: list[dict]) -> list[dict]:
    """One candidate: the turn's own question and answer."""
    questions = {q["question_id"]: q["question_text"] for q in read_json(SUBSET)["questions"]}
    answers = {q["question_id"]: q["answer_text"] for q in read_json(GOLD)["questions"]}
    return [
        {**r, "candidate_answers": [{
            "question_id": r["conversation_id"],
            "answer": f"Question: {questions[r['conversation_id']]} Answer: {answers[r['conversation_id']]}",
        }]}
        for r in rows
    ]


def gold_turn_labels(rows: list[dict], where: dict) -> pd.DataFrame:
    raw = {q["question_id"]: q for q in read_json(RAW)}
    session_label = {(x["question_id"], x["session_id"]): x["label_supervised"] for x in read_json(SESSION_LABELS)["labels"]}
    out = []
    for r in rows:
        qid, session, turn = where[r["sample_id"]]
        i = session["session_index"]
        assert raw[qid]["haystack_session_ids"][i] == session["session_id"], r["sample_id"]
        raw_turn = raw[qid]["haystack_sessions"][i][turn["turn_index"]]
        assert raw_turn["content"] == turn["text"], r["sample_id"]
        out.append({
            "sample_id": r["sample_id"],
            "label_supervised_turn": int(bool(raw_turn.get("has_answer"))),
            "label_supervised_session": int(session_label[(qid, session["session_id"])]),
            "is_abstention_question": qid.endswith("_abs"),
        })
    return pd.DataFrame(out)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, where = load_turn_rows()
    for name in NAMES:
        data = add_candidates(rows) if name == "semantic" else rows
        (OUT / f"{name}_input.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")

    ids = [r["sample_id"] for r in rows]
    for name in NAMES:
        saved = read_jsonl(OUT / f"{name}_input.jsonl")
        assert [r["sample_id"] for r in saved] == ids and len(set(ids)) == 12220, name
        expected = COMMON + (["candidate_answers"] if name == "semantic" else [])
        assert all(list(r) == expected for r in saved), name

    gold = gold_turn_labels(rows, where)
    assert len(gold) == 12220 and gold["label_supervised_turn"].sum() == 48
    gold.to_parquet(OUT / "gold_turn_labels.parquet", index=False)

    print("rows:", {n: len(read_jsonl(OUT / f"{n}_input.jsonl")) for n in NAMES}, "gold:", len(gold))
    print("truncated rows:", sum(r["truncated"] for r in rows),
          "| current turn cut:", sum(len(where[i][2]["text"]) > MAX_CHARS for i in ids))
    print("gold positives:", gold[["label_supervised_turn", "label_supervised_session", "is_abstention_question"]].sum().to_dict())
    semantic = read_jsonl(OUT / "semantic_input.jsonl")
    for i in (2, 5000, 11000):
        r = semantic[i]
        print(json.dumps({**r, "text": r["text"][:150], "context": f"{len(r['context'])} turns"}, ensure_ascii=False))
    for path in sorted(OUT.iterdir()):
        print(path.name, "sha256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
