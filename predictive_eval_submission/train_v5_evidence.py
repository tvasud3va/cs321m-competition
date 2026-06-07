"""train v5 interpretable evidence artifacts"""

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
OUT = Path(__file__).parent / "submission" / "v5_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 300_000
EPOCHS = 5
LR = 0.03
L2 = 1e-5


MATH_MARKERS = {
    "calculate",
    "equation",
    "formula",
    "integer",
    "probability",
    "solve",
    "sum",
    "triangle",
    "variable",
}
CODE_MARKERS = {
    "algorithm",
    "class",
    "code",
    "function",
    "java",
    "python",
    "return",
    "runtime",
}
DOMAIN_MARKERS = {
    "bio": {"biology", "cell", "gene", "protein", "species"},
    "chem": {"acid", "atom", "bond", "chemical", "molecule", "reaction"},
    "law": {"case", "court", "law", "legal", "statute"},
    "medicine": {"clinical", "disease", "doctor", "medical", "patient"},
    "physics": {"energy", "force", "mass", "motion", "velocity"},
}


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def tokens(value: Any) -> list[str]:
    return TOKEN_RE.findall(normalize(value))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    p = min(0.9999, max(0.0001, p))
    return math.log(p / (1.0 - p))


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


def feature_names(ex: dict[str, str]) -> list[str]:
    item = ex["item_content"]
    subject = normalize(ex["subject_content"])
    benchmark = normalize(ex["benchmark"])
    condition = normalize(ex["condition"])
    toks = tokens(item)
    tokset = set(toks)
    text = normalize(item)
    word_count = len(toks)
    number_count = sum(token.isdigit() for token in toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    names = [
        "bias",
        f"benchmark={benchmark}",
        f"condition={condition}",
        f"subject={subject}",
        f"length_bucket={min(400, 50 * (word_count // 50))}",
        f"numbers={min(5, number_count)}",
    ]
    if word_count < 25:
        names.append("short_item")
    if word_count > 180:
        names.append("long_item")
    if number_count > 0:
        names.append("has_numbers")
    if any(tok in MATH_MARKERS for tok in tokset) or any(ch in item for ch in "=+*/^"):
        names.append("type_math")
        names.append(f"subject_type={subject}||math")
    if any(tok in CODE_MARKERS for tok in tokset) or "```" in item:
        names.append("type_code")
        names.append(f"subject_type={subject}||code")
    if option_markers >= 3 or "multiple choice" in text:
        names.append("type_multiple_choice")
    if "table" in tokset or "|" in item:
        names.append("type_table")
    if "image" in tokset or "diagram" in tokset or "figure" in tokset:
        names.append("type_visual")
    for domain, markers in DOMAIN_MARKERS.items():
        if any(tok in markers for tok in tokset):
            names.append(f"domain={domain}")
            names.append(f"subject_domain={subject}||{domain}")
    return names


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
    examples: list[tuple[list[str], float]] = []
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
            examples.append((feature_names(ex), y))
            total += y
            if len(examples) >= MAX_ROWS:
                break
        if len(examples) >= MAX_ROWS:
            break
    global_mean = total / max(1, len(examples))
    bias = logit(global_mean)
    weights: dict[str, float] = {}
    rng = random.Random(321)
    for epoch in range(EPOCHS):
        rng.shuffle(examples)
        for names, y in examples:
            score = bias + sum(weights.get(name, 0.0) for name in names)
            pred = sigmoid(score)
            grad = pred - y
            bias -= LR * grad * 0.05
            step = LR * grad / max(1.0, math.sqrt(len(names)))
            for name in names:
                old = weights.get(name, 0.0)
                weights[name] = old * (1.0 - LR * L2) - step
    keep = {k: round(v, 7) for k, v in weights.items() if abs(v) >= 0.002}
    tables = {
        table: {
            key: {"mean": s / n, "count": n}
            for key, (s, n) in rows.items()
            if n > 0
        }
        for table, rows in stats.items()
    }
    artifact = {
        "version": "v5_evidence",
        "dataset": DATASET_ID,
        "num_rows_used": len(examples),
        "global_mean": global_mean,
        "tables": tables,
        "feature_model": {
            "bias": round(bias, 7),
            "scale": 0.6,
            "weights": keep,
        },
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {len(examples)} rows with {len(keep)} feature weights")


if __name__ == "__main__":
    main()
