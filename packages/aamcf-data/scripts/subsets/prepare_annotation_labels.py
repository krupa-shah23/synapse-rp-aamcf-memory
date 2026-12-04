"""Create companion gold/overlap label files for the shared subsets.

This script consumes the existing label Parquets produced by the repository's
label builders. It does not regenerate subsets or recompute either label.
Run from ``packages/aamcf-data``::

    ..\\..\\.venv\\Scripts\\python.exe scripts/subsets/prepare_annotation_labels.py
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ANNOTATION_DIR = ROOT / "data" / "annotation"


def stable_id(prefix: str, *parts: Any) -> str:
    return prefix + "_" + "_".join(str(part).replace("/", "-") for part in parts)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sha256(path)


def load_manifest() -> dict[str, Any]:
    return json.loads((ANNOTATION_DIR / "subset_manifest.json").read_text(encoding="utf-8"))


def locomo_labels(subset: dict[str, Any], label_path: Path) -> tuple[dict[str, Any], dict[str, int]]:
    labels = pd.read_parquet(label_path, columns=["conversation_id", "turn_id", "label_supervised", "label_overlap"])
    keyed = labels.set_index(["conversation_id", "turn_id"])
    if not keyed.index.is_unique:
        raise ValueError("LoCoMo label table has duplicate (conversation_id, turn_id) keys")

    rows = []
    for conversation in subset["conversations"]:
        conversation_id = conversation["conversation_id"]
        for session in conversation["sessions"]:
            for turn in session["turns"]:
                key = (conversation_id, turn["turn_id"])
                if key not in keyed.index:
                    raise KeyError(f"Missing LoCoMo label for {key}")
                label = keyed.loc[key]
                rows.append({
                    "sample_id": turn["sample_id"],
                    "source_id": f"{conversation_id}::{turn['turn_id']}",
                    "conversation_id": conversation_id,
                    "turn_id": turn["turn_id"],
                    "label_supervised": int(label["label_supervised"]),
                    "label_overlap": int(label["label_overlap"]),
                })
    return {"schema_version": 1, "dataset": "locomo", "label_unit": "turn", "label_source": str(label_path), "labels": rows}, label_counts(rows)


def longmemeval_labels(subset: dict[str, Any], label_path: Path) -> tuple[dict[str, Any], dict[str, int]]:
    labels = pd.read_parquet(label_path, columns=["question_id", "session_id", "label_supervised", "label_overlap"])
    duplicate_groups = labels.groupby(["question_id", "session_id"])[["label_supervised", "label_overlap"]].nunique()
    if ((duplicate_groups > 1).any(axis=1)).any():
        raise ValueError("LongMemEval label table has conflicting duplicate composite keys")
    # The existing table can repeat an identical session instance in a question's
    # haystack. Collapse only exact duplicate labels; do not recompute labels.
    keyed = labels.drop_duplicates(["question_id", "session_id"]).set_index(["question_id", "session_id"])

    rows = []
    for question in subset["questions"]:
        question_id = question["question_id"]
        for session in question["sessions"]:
            key = (question_id, session["session_id"])
            if key not in keyed.index:
                raise KeyError(f"Missing LongMemEval label for {key}")
            label = keyed.loc[key]
            rows.append({
                "sample_id": stable_id("lme", question_id, session["session_id"]),
                "source_id": f"{question_id}::{session['session_id']}",
                "question_id": question_id,
                "session_id": session["session_id"],
                "label_supervised": int(label["label_supervised"]),
                "label_overlap": int(label["label_overlap"]),
            })
    return {"schema_version": 1, "dataset": "longmemeval_s", "label_unit": "session", "label_source": str(label_path), "labels": rows}, label_counts(rows)


def label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {"row_count": len(rows), "label_supervised_positive": sum(row["label_supervised"] for row in rows), "label_overlap_positive": sum(row["label_overlap"] for row in rows)}


def update_manifest(manifest: dict[str, Any], output_checksums: dict[str, str], counts: dict[str, dict[str, int]]) -> None:
    manifest["output_files"] = [
        "locomo_full.json",
        "locomo_full_labels.json",
        "msc_subset_5000.json",
        "longmemeval_subset_25.json",
        "longmemeval_subset_25_labels.json",
        "longmemeval_subset_25_gold.json",
        "subset_manifest.json",
    ]
    manifest["label_files"] = {
        "locomo_full_labels.json": {"dataset": "LoCoMo", "unit": "turn", "source": "existing data/locomo/locomo_labels.parquet", "counts": counts["locomo"]},
        "longmemeval_subset_25_labels.json": {"dataset": "LongMemEval-S", "unit": "session", "source": "existing data/longmemeval/longmemeval_labels.parquet", "counts": counts["longmemeval"]},
        "msc_subset_5000_labels.json": {"dataset": "MSC", "status": "pending", "reason": "MSC has no QA/evidence annotations required by the existing LRE procedure; no gold or LRE overlap labels were invented."},
    }
    manifest["label_status"] = {
        "locomo": "existing gold and overlap labels attached",
        "longmemeval": "existing gold and overlap labels attached",
        "msc": "pending; requires a new labeling rule or human annotation",
    }
    manifest["sha256"].update(output_checksums)
    manifest["sha256"]["subset_manifest.json"] = None
    basis = copy.deepcopy(manifest)
    manifest["sha256"]["subset_manifest.json"] = hashlib.sha256((json.dumps(basis, ensure_ascii=False, indent=2) + "\n").encode("utf-8")).hexdigest()


def main() -> None:
    manifest = load_manifest()
    locomo_subset = json.loads((ANNOTATION_DIR / "locomo_full.json").read_text(encoding="utf-8"))
    lme_subset = json.loads((ANNOTATION_DIR / "longmemeval_subset_25.json").read_text(encoding="utf-8"))
    locomo_output, locomo_counts = locomo_labels(locomo_subset, ROOT / "data" / "locomo" / "locomo_labels.parquet")
    lme_output, lme_counts = longmemeval_labels(lme_subset, ROOT / "data" / "longmemeval" / "longmemeval_labels.parquet")
    checksums = {
        "locomo_full_labels.json": write_json(ANNOTATION_DIR / "locomo_full_labels.json", locomo_output),
        "longmemeval_subset_25_labels.json": write_json(ANNOTATION_DIR / "longmemeval_subset_25_labels.json", lme_output),
    }
    manifest["counts"]["labels"] = {"locomo": locomo_counts, "longmemeval": lme_counts, "msc": {"status": "pending"}}
    update_manifest(manifest, checksums, {"locomo": locomo_counts, "longmemeval": lme_counts})
    write_json(ANNOTATION_DIR / "subset_manifest.json", manifest)
    print(json.dumps({"label_counts": manifest["counts"]["labels"], "msc_status": manifest["label_status"]["msc"]}, indent=2))


if __name__ == "__main__":
    main()
