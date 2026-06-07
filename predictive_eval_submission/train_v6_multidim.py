"""train v6 multidimensional measurement artifacts"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "v6_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 300_000
DIMENSIONS = ("general", "math", "code", "science", "medicine", "law", "visual", "long", "multiple_choice")
MATH_MARKERS = {"calculate", "equation", "formula", "integer", "probability", "solve", "sum", "triangle", "variable"}
CODE_MARKERS = {"algorithm", "class", "code", "function", "java", "python", "return", "runtime"}
SCIENCE_MARKERS = {"biology", "cell", "chemical", "energy", "force", "gene", "molecule", "physics", "protein", "species"}
MEDICINE_MARKERS = {"clinical", "disease", "doctor", "medical", "patient", "symptom", "treatment"}
LAW_MARKERS = {"case", "court", "law", "legal", "plaintiff", "statute"}
VISUAL_MARKERS = {"diagram", "figure", "image", "plot", "picture", "shown"}


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def tokens(value: Any) -> list[str]:
    return TOKEN_RE.findall(normalize(value))


def logit(p: float) -> float:
    p = min(0.9999, max(0.0001, p))
    return math.log(p / (1.0 - p))


def shrunk_logit(total: float, count: int, prior: float, strength: float) -> float:
    return logit((total + prior * strength) / (count + strength))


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


def item_dimensions(item: str) -> list[str]:
    toks = tokens(item)
    tokset = set(toks)
    text = normalize(item)
    dims = ["general"]
    word_count = len(toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    if any(tok in MATH_MARKERS for tok in tokset) or any(ch in item for ch in "=+*/^"):
        dims.append("math")
    if any(tok in CODE_MARKERS for tok in tokset) or "```" in item:
        dims.append("code")
    if any(tok in SCIENCE_MARKERS for tok in tokset):
        dims.append("science")
    if any(tok in MEDICINE_MARKERS for tok in tokset):
        dims.append("medicine")
    if any(tok in LAW_MARKERS for tok in tokset):
        dims.append("law")
    if any(tok in VISUAL_MARKERS for tok in tokset):
        dims.append("visual")
    if word_count > 180:
        dims.append("long")
    if option_markers >= 3 or "multiple choice" in text:
        dims.append("multiple_choice")
    return dims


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
    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    subject_dim: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    dim_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    total = 0.0
    count = 0
    for filename in response_files:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        df = pd.read_parquet(path).fillna("")
        for row in df.to_dict("records"):
            y = label_value(row)
            if y is None:
                continue
            item = items_by_id.get(row.get("item_id"), {})
            subject = subjects_by_id.get(row.get("subject_id"), {})
            subject_key = normalize(render_subject_content(subject, str(row.get("subject_id") or "")))
            benchmark = normalize(row.get("benchmark_id") or "")
            condition = normalize(row.get("test_condition") or "none")
            dims = item_dimensions(str(item.get("content") or ""))
            add(stats, "subject", subject_key, y)
            add(stats, "benchmark", benchmark, y)
            add(stats, "condition", condition, y)
            add(stats, "subject_benchmark", f"{subject_key} || {benchmark}", y)
            add(stats, "benchmark_condition", f"{benchmark} || {condition}", y)
            for dim in dims:
                subject_dim[subject_key][dim][0] += y
                subject_dim[subject_key][dim][1] += 1
                dim_stats[dim][0] += y
                dim_stats[dim][1] += 1
            total += y
            count += 1
            if count >= MAX_ROWS:
                break
        if count >= MAX_ROWS:
            break
    global_mean = total / max(1, count)
    global_logit = logit(global_mean)
    subject_abilities = {}
    for subject_key, dims in subject_dim.items():
        subject_abilities[subject_key] = {}
        general_total, general_count = dims.get("general", [0.0, 0])
        general_ability = shrunk_logit(general_total, general_count, global_mean, 120.0) - global_logit
        for dim in DIMENSIONS:
            dim_total, dim_count = dims.get(dim, [0.0, 0])
            strength = 80.0 if dim == "general" else 45.0
            ability = shrunk_logit(dim_total, dim_count, global_mean, strength) - global_logit
            if dim != "general":
                ability = 0.55 * ability + 0.45 * general_ability
            subject_abilities[subject_key][dim] = round(max(-3.0, min(3.0, ability)), 6)
    benchmark_offset = {
        key: round(max(-2.5, min(2.5, shrunk_logit(s, n, global_mean, 250.0) - global_logit)), 6)
        for key, (s, n) in stats["benchmark"].items()
    }
    condition_offset = {
        key: round(max(-1.5, min(1.5, shrunk_logit(s, n, global_mean, 300.0) - global_logit)), 6)
        for key, (s, n) in stats["condition"].items()
    }
    dim_offset = {
        key: round(max(-1.5, min(1.5, shrunk_logit(s, n, global_mean, 200.0) - global_logit)), 6)
        for key, (s, n) in dim_stats.items()
    }
    tables = {
        table: {
            key: {"mean": s / n, "count": n}
            for key, (s, n) in rows.items()
            if n > 0
        }
        for table, rows in stats.items()
    }
    artifact = {
        "version": "v6_multidim",
        "dataset": DATASET_ID,
        "num_rows_used": count,
        "global_mean": global_mean,
        "tables": tables,
        "multidim_model": {
            "scale": 0.35,
            "subject_abilities": subject_abilities,
            "benchmark_offset": benchmark_offset,
            "condition_offset": condition_offset,
            "dim_offset": dim_offset,
        },
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {count} rows with {len(subject_abilities)} subject profiles")


if __name__ == "__main__":
    main()
