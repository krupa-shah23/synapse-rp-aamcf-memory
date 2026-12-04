"""Prepare reproducible shared annotation subsets for AAMCF.

Run from ``packages/aamcf-data``::

    uv run python scripts/subsets/prepare_annotation_subsets.py \
        --msc-root data/msc/msc

The MSC reader targets the official ParlAI ``msc_v0.1`` layout.  A complete
history is sampled by ``initial_data_id``; session records are never sampled
independently and repeated historical context is counted only once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SEED = 42
TARGET_MSC_UTTERANCES = 5_000
LME_QUESTION_COUNT = 25


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sha256(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(prefix: str, *parts: Any) -> str:
    return prefix + "_" + "_".join(str(part).replace("/", "-") for part in parts)


def select_stratified_questions(questions: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Select exactly n questions using largest-remainder category quotas."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for question in questions:
        groups[str(question.get("question_type", "unknown"))].append(question)
    if n < len(groups):
        raise ValueError(f"Cannot give every category one item with n={n}: {sorted(groups)}")

    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    total = len(questions)
    raw = {key: n * len(values) / total for key, values in groups.items()}
    quota = {key: min(len(groups[key]), max(1, int(raw[key]))) for key in groups}
    while sum(quota.values()) < n:
        candidates = [key for key in groups if quota[key] < len(groups[key])]
        key = max(candidates, key=lambda item: (raw[item] - quota[item], len(groups[item]), item))
        quota[key] += 1
    while sum(quota.values()) > n:
        candidates = [key for key in groups if quota[key] > 1]
        key = min(candidates, key=lambda item: (raw[item] - quota[item], len(groups[item]), item))
        quota[key] -= 1

    selected = [item for key in sorted(groups) for item in groups[key][: quota[key]]]
    selected.sort(key=lambda item: item["question_id"])
    return selected


def prepare_locomo(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    conversations = read_json(path)
    records = []
    for conversation in conversations:
        conv_id = conversation["sample_id"]
        sessions = []
        raw = conversation["conversation"]
        session_keys = sorted(
            (key for key in raw if key.startswith("session_") and not key.endswith("_date_time")),
            key=lambda key: int(key.split("_")[1]),
        )
        for session_key in session_keys:
            session_num = int(session_key.split("_")[1])
            turns = []
            for index, turn in enumerate(raw[session_key]):
                turns.append({
                    "sample_id": stable_id("locomo", conv_id, f"s{session_num}", index),
                    "conversation_id": conv_id,
                    "session_id": f"{conv_id}_s{session_num}",
                    "session_num": session_num,
                    "turn_id": turn.get("dia_id"),
                    "turn_index": index,
                    "speaker_id": turn.get("speaker"),
                    "text": turn.get("text", ""),
                    "image_caption": turn.get("blip_caption"),
                    "image_url": turn.get("img_url"),
                })
            sessions.append({"session_id": f"{conv_id}_s{session_num}", "session_num": session_num, "turns": turns})
        qa = []
        for index, item in enumerate(conversation.get("qa", [])):
            qa.append({
                "question_id": stable_id("locomo", conv_id, f"q{index}"),
                "conversation_id": conv_id,
                "question_text": item.get("question", ""),
                "answer_text": str(item.get("answer", "")),
                "category": item.get("category"),
                "evidence_turn_ids": item.get("evidence", []),
            })
        records.append({"conversation_id": conv_id, "sessions": sessions, "questions": qa})
    output = {"schema_version": 1, "dataset": "locomo", "source_file": path.name, "conversations": records}
    stats = {"conversation_count": len(records), "session_count": sum(len(x["sessions"]) for x in records), "utterance_count": sum(len(s["turns"]) for x in records for s in x["sessions"])}
    return output, stats


def prepare_longmemeval(path: Path, seed: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, int]]:
    questions = read_json(path)
    selected = select_stratified_questions(questions, LME_QUESTION_COUNT, seed)
    safe_records = []
    gold_records = []
    for question in selected:
        qid = question["question_id"]
        sessions = []
        for session_index, (session_id, date, turns) in enumerate(zip(question["haystack_session_ids"], question["haystack_dates"], question["haystack_sessions"])):
            normalized_turns = [{"sample_id": stable_id("lme", qid, session_id, i), "turn_index": i, "speaker_id": turn.get("role"), "text": turn.get("content", "")} for i, turn in enumerate(turns)]
            sessions.append({"session_id": session_id, "session_index": session_index, "date": date, "turns": normalized_turns})
        safe_records.append({"question_id": qid, "question_type": question.get("question_type"), "question_text": question.get("question", ""), "question_date": question.get("question_date"), "sessions": sessions})
        gold_records.append({"question_id": qid, "answer_text": str(question.get("answer", "")), "answer_session_ids": question.get("answer_session_ids", [])})
    safe_output = {"schema_version": 1, "dataset": "longmemeval_s", "source_file": path.name, "annotation_safe": True, "questions": safe_records}
    gold_output = {"schema_version": 1, "dataset": "longmemeval_s", "source_file": path.name, "evaluation_only": True, "questions": gold_records}
    stats = {"question_count": len(safe_records), "session_instance_count": sum(len(q["sessions"]) for q in safe_records), "utterance_count": sum(len(s["turns"]) for q in safe_records for s in q["sessions"])}
    category_counts = dict(sorted(Counter(str(q.get("question_type", "unknown")) for q in selected).items()))
    return safe_output, gold_output, stats, category_counts


def session_from_record(record: dict[str, Any], session_num: int, source: str, summary: dict[str, Any] | None = None) -> dict[str, Any]:
    turns = []
    summary_turns = (summary or {}).get("dialog", [])
    for index, turn in enumerate(record.get("dialog", [])):
        summary_turn = summary_turns[index] if index < len(summary_turns) else {}
        turns.append({
            "sample_id": stable_id("msc", record["initial_data_id"], f"s{session_num}", index),
            "session_id": f"{record['initial_data_id']}_s{session_num}",
            "turn_index": index,
            "speaker_id": turn.get("id"),
            "text": turn.get("text", ""),
            "source_turn_id": turn.get("convai2_id"),
            "human_summary": summary_turn.get("persona_text"),
            "human_summary_facts": summary_turn.get("agg_persona_list", []),
        })
    summary_available = any(turn["human_summary"] is not None or turn["human_summary_facts"] for turn in turns)
    return {"session_id": f"{record['initial_data_id']}_s{session_num}", "source_session_id": record.get("metadata", {}).get("session_id"), "session_num": session_num, "source_file": source, "summary_available": summary_available, "personas": record.get("personas", []), "time_gap": record.get("previous_dialogs", [{}])[-1].get("time_back") if record.get("previous_dialogs") else None, "turns": turns}


def prepare_msc(root: Path, seed: int) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    dialogue_root = root / "msc_dialogue"
    summary_root = root / "msc_personasummary"
    grouped: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    summary_records: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(dialogue_root.glob("session_*/train.txt")):
        session_num = int(path.parent.name.split("_")[1])
        for record in read_jsonl(path):
            initial_id = record.get("initial_data_id") or record["metadata"]["initial_data_id"]
            record["initial_data_id"] = initial_id
            grouped[initial_id][session_num] = {"record": record, "source": str(path.relative_to(root))}
    for path in sorted(summary_root.glob("session_*/train.txt")):
        session_num = int(path.parent.name.split("_")[1])
        for record in read_jsonl(path):
            summary_records[(record["initial_data_id"], session_num)] = record

    rng = random.Random(seed)
    ids = list(grouped)
    rng.shuffle(ids)
    selected = []
    total = 0
    for initial_id in ids:
        sessions = grouped[initial_id]
        session_payloads: dict[int, dict[str, Any]] = {}
        for current_num, item in sorted(sessions.items()):
            record = item["record"]
            for previous_num, previous in enumerate(record.get("previous_dialogs", []), start=1):
                session_payloads.setdefault(previous_num, previous)
            session_payloads[current_num] = record
        count = sum(len(payload.get("dialog", [])) for payload in session_payloads.values())
        selected.append((initial_id, count))
        total += count
        if total >= TARGET_MSC_UTTERANCES:
            break

    histories = []
    for initial_id, _ in selected:
        session_records = grouped[initial_id]
        all_sessions: dict[int, tuple[dict[str, Any], str]] = {}
        for current_num, item in sorted(session_records.items()):
            record = item["record"]
            for previous_num, previous in enumerate(record.get("previous_dialogs", []), start=1):
                all_sessions.setdefault(
                    previous_num,
                    ({"initial_data_id": initial_id, "dialog": previous.get("dialog", []), "personas": previous.get("personas", []), "previous_dialogs": []}, item["source"]),
                )
            all_sessions[current_num] = (record, item["source"])
        sessions = [
            session_from_record(record, session_num, source, summary_records.get((initial_id, session_num)))
            for session_num, (record, source) in sorted(all_sessions.items())
        ]
        histories.append({"history_id": stable_id("msc", initial_id), "source_initial_data_id": initial_id, "split": "train", "initial_personas": session_records[min(session_records)]["record"].get("init_personas", []), "sessions": sessions})
    output = {"schema_version": 1, "dataset": "msc", "source": "ParlAI msc_v0.1", "selection": "seeded shuffle of complete initial_data_id histories until at least 5,000 unique utterances", "histories": histories}
    all_sessions = [s for h in histories for s in h["sessions"]]
    all_turns = [turn for session in all_sessions for turn in session["turns"]]
    stats = {"history_count": len(histories), "session_count": len(all_sessions), "utterance_count": len(all_turns), "sessions_with_summaries": sum(session["summary_available"] for session in all_sessions), "sessions_without_summaries": sum(not session["summary_available"] for session in all_sessions), "utterances_with_speaker_ids": sum(turn["speaker_id"] is not None for turn in all_turns), "utterances_without_speaker_ids": sum(turn["speaker_id"] is None for turn in all_turns), "utterances_with_source_turn_ids": sum(turn["source_turn_id"] is not None for turn in all_turns), "utterances_without_source_turn_ids": sum(turn["source_turn_id"] is None for turn in all_turns)}
    return output, stats, [initial_id for initial_id, _ in selected]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locomo", type=Path, default=Path("data/locomo/locomo10.json"))
    parser.add_argument("--longmemeval", type=Path, default=Path("data/longmemeval/longmemeval_s_cleaned.json"))
    parser.add_argument("--msc-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/annotation"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    locomo, locomo_stats = prepare_locomo(args.locomo)
    lme, lme_gold, lme_stats, lme_categories = prepare_longmemeval(args.longmemeval, args.seed)
    msc, msc_stats, msc_ids = prepare_msc(args.msc_root, args.seed)
    outputs = {"locomo_full.json": locomo, "longmemeval_subset_25.json": lme, "longmemeval_subset_25_gold.json": lme_gold, "msc_subset_5000.json": msc}
    checksums = {name: write_json(args.output_dir / name, value) for name, value in outputs.items()}
    manifest = {"schema_version": 1, "seed": args.seed, "sources": {"locomo": {"path": str(args.locomo), "dataset_version": "locomo10.json"}, "longmemeval": {"path": str(args.longmemeval), "dataset_version": "LongMemEval-S cleaned"}, "msc": {"path": str(args.msc_root), "dataset_version": "ParlAI msc_v0.1"}}, "output_files": [*outputs, "subset_manifest.json"], "selection": {"locomo": "all 10 source conversations", "longmemeval": "exactly 25 questions with largest-remainder proportional stratification by question_type", "msc": "seeded shuffle of complete train histories grouped by initial_data_id; count each historical utterance once; stop after reaching target without truncating a history"}, "selected_ids": {"locomo_conversation_ids": [x["conversation_id"] for x in locomo["conversations"]], "longmemeval_question_ids": [x["question_id"] for x in lme["questions"]], "longmemeval_question_type_counts": lme_categories, "msc_initial_data_ids": msc_ids}, "counts": {"locomo": locomo_stats, "longmemeval": lme_stats, "msc": msc_stats}, "longmemeval_fields": {"annotation_safe_file": "longmemeval_subset_25.json", "gold_only_file": "longmemeval_subset_25_gold.json", "annotation_safe_excludes": ["answer_text", "answer_session_ids"], "gold_only_contains": ["answer_text", "answer_session_ids"]}, "msc_metadata": {"generated_fields": ["history_id", "session_id", "sample_id"], "source_fields_not_invented": ["speaker_id", "source_turn_id", "source_session_id"], "previous_session_missing_source_ids": "Official previous_dialogs entries provide neither speaker IDs nor source turn IDs; these fields remain null."}, "sha256": {**checksums, "subset_manifest.json": None}, "manifest_checksum_basis": "SHA-256 of subset_manifest.json with sha256.subset_manifest.json set to null"}
    manifest_path = args.output_dir / "subset_manifest.json"
    manifest_basis = json.loads(json.dumps(manifest))
    manifest_basis["sha256"]["subset_manifest.json"] = None
    manifest["sha256"]["subset_manifest.json"] = hashlib.sha256(
        (json.dumps(manifest_basis, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    ).hexdigest()
    write_json(manifest_path, manifest)
    print(json.dumps({"output_dir": str(args.output_dir), "counts": manifest["counts"], "longmemeval_question_type_counts": lme_categories}, indent=2))


if __name__ == "__main__":
    main()
