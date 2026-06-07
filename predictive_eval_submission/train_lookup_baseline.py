from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "baseline_artifacts.json"


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def numeric_label(row: dict[str, Any]) -> float | None:
    for key in ("label", "response", "score", "correct"):
        if key not in row:
            continue
        try:
            value = float(row[key])
        except (TypeError, ValueError):
            continue
        if value != value:
            return None
        return min(1.0, max(0.0, value))
    return None


def add(stats: dict[str, dict[str, list[float]]], table: str, key: str, y: float) -> None:
    stats[table][key][0] += y
    stats[table][key][1] += 1


def main() -> None:
    from datasets import Features, Value, load_dataset
    from huggingface_hub import HfApi

    registry_files = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
    repo_files = HfApi().list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(
        name
        for name in repo_files
        if name.endswith(".parquet")
        and name not in registry_files
        and not name.endswith("_traces.parquet")
    )
    response_features = Features(
        {
            "subject_id": Value("string"),
            "item_id": Value("string"),
            "benchmark_id": Value("string"),
            "trial": Value("int64"),
            "test_condition": Value("string"),
            "response": Value("float64"),
            "correct_answer": Value("string"),
            "trace": Value("string"),
        }
    )
    responses = load_dataset(
        DATASET_ID,
        data_files=response_files,
        features=response_features,
        split="train",
    )
    items = load_dataset(DATASET_ID, data_files="items.parquet", split="train")
    subjects = load_dataset(DATASET_ID, data_files="subjects.parquet", split="train")

    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}

    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    total = 0.0
    count = 0

    for row in responses:
        y = numeric_label(row)
        if y is None:
            continue

        subject_row = subjects_by_id.get(row["subject_id"], {})
        item_row = items_by_id.get(row["item_id"], {})
        benchmark = normalize(row.get("benchmark_id"))
        condition = normalize(row.get("test_condition") or "none")
        subject = normalize(render_subject_content(subject_row, row["subject_id"]))
        item_words = len(str(item_row.get("content") or "").split())

        add(stats, "benchmark", benchmark, y)
        add(stats, "condition", condition, y)
        add(stats, "subject", subject, y)
        add(stats, "subject_benchmark", f"{subject} || {benchmark}", y)
        add(stats, "benchmark_condition", f"{benchmark} || {condition}", y)
        if item_words:
            bucket = min(500, 50 * (item_words // 50))
            add(stats, "item_length_bucket", str(bucket), y)
        total += y
        count += 1

    tables = {}
    for table, rows in stats.items():
        tables[table] = {
            key: {"mean": s / n, "count": n}
            for key, (s, n) in rows.items()
            if n > 0
        }

    artifact = {
        "dataset": DATASET_ID,
        "num_rows_used": count,
        "global_mean": total / count if count else 0.62,
        "tables": tables,
    }
    OUT.write_text(json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Wrote {OUT} from {count} rows")


def render_subject_content(subject: dict[str, Any], fallback_subject_id: str) -> str:
    display_name = subject.get("display_name") or fallback_subject_id
    lines = [f"Name: {display_name}"]
    optional_fields = (
        ("provider", "Organization"),
        ("params", "Parameters"),
        ("release_date", "Released"),
        ("family", "Family"),
    )
    for key, label in optional_fields:
        value = subject.get(key)
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
