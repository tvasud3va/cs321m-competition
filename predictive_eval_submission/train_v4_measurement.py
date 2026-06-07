"""train v4 measurement artifacts from public huggingface parquet files"""

from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "v4_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
DIM = 2**18
EPOCHS = 2
LR = 0.045
L2 = 1e-6
MAX_ROWS = 300_000


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def stable_hash(text: str) -> int:
    value = 2166136261
    for byte in text.encode("utf-8", errors="ignore"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize(text))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    p = min(0.9999, max(0.0001, p))
    return math.log(p / (1.0 - p))


def shrunk_logit(total: float, count: int, prior_mean: float, strength: float) -> float:
    mean = (total + prior_mean * strength) / (count + strength)
    return logit(mean)


def render_subject_content(subject: dict[str, Any], fallback_subject_id: str) -> str:
    display_name = subject.get("display_name") or fallback_subject_id
    lines = [f"Name: {display_name}"]
    for key, label in (
        ("provider", "Organization"),
        ("params", "Parameters"),
        ("release_date", "Released"),
        ("family", "Family"),
    ):
        value = subject.get(key)
        if value:
            lines.append(f"{label}: {value}")
    return "\n".join(lines)


def label_value(row: dict[str, Any]) -> float | None:
    try:
        value = float(row.get("response"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return min(1.0, max(0.0, value))


def item_feature_indices(item_content: str) -> list[int]:
    toks = tokens(item_content)
    idxs = [stable_hash(f"i:{tok}") % DIM for tok in toks]
    idxs.extend(stable_hash(f"ib:{left}_{right}") % DIM for left, right in zip(toks, toks[1:]))
    return idxs


def add(stats: dict[str, dict[str, list[float]]], table: str, key: str, y: float) -> None:
    stats[table][key][0] += y
    stats[table][key][1] += 1


def main() -> None:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(
        name
        for name in repo_files
        if name.endswith(".parquet")
        and name not in REGISTRY_FILES
        and not name.endswith("_traces.parquet")
    )

    items_path = hf_hub_download(DATASET_ID, "items.parquet", repo_type="dataset")
    subjects_path = hf_hub_download(DATASET_ID, "subjects.parquet", repo_type="dataset")
    items = pd.read_parquet(items_path).fillna("").to_dict("records")
    subjects = pd.read_parquet(subjects_path).fillna("").to_dict("records")
    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}

    examples: list[tuple[dict[str, str], float]] = []
    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    total = 0.0

    for filename in response_files:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        df = pd.read_parquet(path).fillna("")
        for row in df.to_dict("records"):
            y = label_value(row)
            if y is None:
                continue
            item = items_by_id.get(row.get("item_id"), {})
            subject = subjects_by_id.get(row.get("subject_id"), {})
            ex = {
                "benchmark": str(row.get("benchmark_id") or ""),
                "condition": str(row.get("test_condition") or "none"),
                "subject_content": render_subject_content(subject, str(row.get("subject_id") or "")),
                "item_content": str(item.get("content") or ""),
            }
            subject_key = normalize(ex["subject_content"])
            benchmark = normalize(ex["benchmark"])
            condition = normalize(ex["condition"])
            add(stats, "subject", subject_key, y)
            add(stats, "benchmark", benchmark, y)
            add(stats, "condition", condition, y)
            add(stats, "subject_benchmark", f"{subject_key} || {benchmark}", y)
            add(stats, "benchmark_condition", f"{benchmark} || {condition}", y)
            examples.append((ex, y))
            total += y
            if len(examples) >= MAX_ROWS:
                break
        if len(examples) >= MAX_ROWS:
            break

    global_mean = total / max(1, len(examples))
    global_logit = logit(global_mean)

    subject_ability = {
        key: shrunk_logit(s, n, global_mean, 80.0) - global_logit
        for key, (s, n) in stats["subject"].items()
    }
    benchmark_offset = {
        key: shrunk_logit(s, n, global_mean, 200.0) - global_logit
        for key, (s, n) in stats["benchmark"].items()
    }
    condition_offset = {
        key: shrunk_logit(s, n, global_mean, 300.0) - global_logit
        for key, (s, n) in stats["condition"].items()
    }

    weights: dict[int, float] = {}
    item_bias = 0.0
    rng = random.Random(321)

    for epoch in range(EPOCHS):
        rng.shuffle(examples)
        for ex, y in examples:
            subject_key = normalize(ex["subject_content"])
            benchmark = normalize(ex["benchmark"])
            condition = normalize(ex["condition"])
            idxs = item_feature_indices(ex["item_content"])
            score = global_logit
            score += subject_ability.get(subject_key, 0.0)
            score += benchmark_offset.get(benchmark, 0.0)
            score += condition_offset.get(condition, 0.0)
            score += item_bias
            score += sum(weights.get(i, 0.0) for i in idxs)
            pred = sigmoid(score)
            grad = pred - y
            item_bias -= LR * grad * 0.2
            step = LR * grad / max(1.0, math.sqrt(len(idxs)))
            for idx in idxs:
                old = weights.get(idx, 0.0)
                new = old * (1.0 - LR * L2) - step
                if abs(new) > 1e-9:
                    weights[idx] = new

    clipped_subject = {k: round(max(-4.0, min(4.0, v)), 6) for k, v in subject_ability.items()}
    clipped_benchmark = {k: round(max(-3.0, min(3.0, v)), 6) for k, v in benchmark_offset.items()}
    clipped_condition = {k: round(max(-2.0, min(2.0, v)), 6) for k, v in condition_offset.items()}
    keep_weights = {str(k): round(v, 7) for k, v in weights.items() if abs(v) >= 0.002}
    tables = {
        table: {
            key: {"mean": s / n, "count": n}
            for key, (s, n) in rows.items()
            if n > 0
        }
        for table, rows in stats.items()
    }
    artifact = {
        "version": "v4_measurement",
        "dataset": DATASET_ID,
        "num_rows_used": len(examples),
        "global_mean": global_mean,
        "tables": tables,
        "measurement_model": {
            "dim": DIM,
            "scale": 1.0,
            "item_bias": round(item_bias, 7),
            "subject_ability": clipped_subject,
            "benchmark_offset": clipped_benchmark,
            "condition_offset": clipped_condition,
            "item_weights": keep_weights,
        },
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {len(examples)} rows with {len(keep_weights)} item weights")


if __name__ == "__main__":
    main()
