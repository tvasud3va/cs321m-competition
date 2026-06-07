"""train v9 kaggle style tabular logistic artifacts"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "v9_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 300_000
MAX_TOKENS = 2500
EPOCHS = 8
LR = 0.025
L2 = 5e-4
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to", "what", "which", "with"}
MATH_MARKERS = {"calculate", "equation", "formula", "integer", "probability", "solve", "sum", "triangle", "variable"}
CODE_MARKERS = {"algorithm", "class", "code", "function", "java", "python", "return", "runtime"}
SCIENCE_MARKERS = {"biology", "cell", "chemical", "energy", "force", "gene", "molecule", "physics", "protein", "species"}
MEDICINE_MARKERS = {"clinical", "disease", "doctor", "medical", "patient", "symptom", "treatment"}
LAW_MARKERS = {"case", "court", "law", "legal", "plaintiff", "statute"}
VISUAL_MARKERS = {"diagram", "figure", "image", "plot", "picture", "shown"}


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def tokens(value: Any) -> list[str]:
    toks = TOKEN_RE.findall(normalize(value))
    seen = []
    used = set()
    for tok in toks:
        if len(tok) <= 2 or tok in STOPWORDS or tok in used:
            continue
        used.add(tok)
        seen.append(tok)
        if len(seen) >= 80:
            break
    return seen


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


def family_key(subject: dict[str, Any]) -> str:
    return normalize(subject.get("family") or subject.get("provider") or "unknown")


def label_value(row: dict[str, Any]) -> float | None:
    try:
        value = float(row.get("response"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return min(1.0, max(0.0, value))


def add(stats: dict[str, list[float]], key: str, y: float) -> None:
    stats[key][0] += y
    stats[key][1] += 1


def make_table(rows: dict[str, list[float]], min_count: int) -> dict[str, dict[str, float | int]]:
    return {key: {"mean": s / n, "count": n} for key, (s, n) in rows.items() if n >= min_count}


def row_mean(table: dict[str, dict[str, float | int]], key: str) -> tuple[float, int] | None:
    row = table.get(key)
    if not row:
        return None
    return float(row["mean"]), int(row["count"])


def mean_delta(table: dict[str, dict[str, float | int]], key: str, shrink: int, global_logit: float) -> float:
    hit = row_mean(table, key)
    if hit is None:
        return 0.0
    mean, count = hit
    weight = count / (count + shrink)
    return weight * (logit(mean) - global_logit)


def token_neighbor(rows: dict[str, dict[str, float | int]], prefix: str, toks: list[str], prior: float) -> float:
    total = 0.0
    weight_total = 0.0
    for tok in toks:
        row = rows.get(f"{prefix}{tok}")
        if not row:
            continue
        mean = float(row["mean"])
        count = int(row["count"])
        weight = min(15.0, math.sqrt(count))
        total += weight * mean
        weight_total += weight
    if weight_total <= 0.0:
        return 0.0
    value = (total / weight_total * weight_total + prior * 8.0) / (weight_total + 8.0)
    return logit(value) - logit(prior)


def params_feature(subject_text: str) -> float:
    text = subject_text.lower()
    for line in text.splitlines():
        if line.startswith("parameters:"):
            raw = line.split(":", 1)[1]
            nums = re.findall(r"\d+(?:\.\d+)?", raw)
            if not nums:
                return 0.0
            value = float(nums[0])
            if "b" in raw:
                value *= 1_000_000_000
            elif "m" in raw:
                value *= 1_000_000
            return math.log1p(value) / 25.0
    return 0.0


def release_year(subject_text: str) -> float:
    match = re.search(r"(20[0-3]\d)", subject_text.lower())
    if not match:
        return 0.0
    return (float(match.group(1)) - 2020.0) / 8.0


def main() -> None:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(name for name in repo_files if name.endswith(".parquet") and name not in REGISTRY_FILES and not name.endswith("_traces.parquet"))
    items_path = hf_hub_download(DATASET_ID, "items.parquet", repo_type="dataset")
    subjects_path = hf_hub_download(DATASET_ID, "subjects.parquet", repo_type="dataset")
    items = pd.read_parquet(items_path).fillna("").to_dict("records")
    subjects = pd.read_parquet(subjects_path).fillna("").to_dict("records")
    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}
    cached = []
    token_counts: Counter[str] = Counter()
    raw_stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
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
            subject_text = render_subject_content(subject, str(row.get("subject_id") or ""))
            item_text = str(item.get("content") or "")
            toks = tokens(item_text)
            for tok in toks:
                token_counts[tok] += 1
            cached.append({
                "subject": normalize(subject_text),
                "family": family_key(subject),
                "benchmark": normalize(row.get("benchmark_id") or ""),
                "condition": normalize(row.get("test_condition") or "none"),
                "subject_text": subject_text,
                "item_text": item_text,
                "tokens": toks,
                "y": y,
            })
            total += y
            count += 1
            if count >= MAX_ROWS:
                break
        if count >= MAX_ROWS:
            break
    global_mean = total / max(1, count)
    global_logit = logit(global_mean)
    vocab = {tok for tok, _ in token_counts.most_common(MAX_TOKENS)}
    table_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    token_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for ex in cached:
        y = ex["y"]
        add(table_stats["subject"], ex["subject"], y)
        add(table_stats["family"], ex["family"], y)
        add(table_stats["benchmark"], ex["benchmark"], y)
        add(table_stats["condition"], ex["condition"], y)
        add(table_stats["subject_benchmark"], f"{ex['subject']} || {ex['benchmark']}", y)
        add(table_stats["benchmark_condition"], f"{ex['benchmark']} || {ex['condition']}", y)
        for tok in ex["tokens"]:
            if tok not in vocab:
                continue
            add(token_stats["global"], tok, y)
            add(token_stats["subject"], f"{ex['subject']}||{tok}", y)
            add(token_stats["family"], f"{ex['family']}||{tok}", y)
    tables = {
        "subject": make_table(table_stats["subject"], 5),
        "family": make_table(table_stats["family"], 10),
        "benchmark": make_table(table_stats["benchmark"], 5),
        "condition": make_table(table_stats["condition"], 5),
        "subject_benchmark": make_table(table_stats["subject_benchmark"], 3),
        "benchmark_condition": make_table(table_stats["benchmark_condition"], 3),
    }
    token_tables = {
        "global": make_table(token_stats["global"], 30),
        "subject": make_table(token_stats["subject"], 6),
        "family": make_table(token_stats["family"], 10),
    }

    def features(ex: dict[str, Any]) -> dict[str, float]:
        toks = ex["tokens"]
        tokset = set(toks)
        text = normalize(ex["item_text"])
        word_count = len(toks)
        number_count = sum(tok.isdigit() for tok in toks)
        option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
        prior_score = global_logit
        prior_score += 0.7 * mean_delta(tables["subject"], ex["subject"], 120, global_logit)
        prior_score += 0.5 * mean_delta(tables["benchmark"], ex["benchmark"], 300, global_logit)
        prior_score += 0.4 * mean_delta(tables["condition"], ex["condition"], 300, global_logit)
        prior_score += 0.5 * mean_delta(tables["subject_benchmark"], f"{ex['subject']} || {ex['benchmark']}", 150, global_logit)
        prior_score += 0.4 * mean_delta(tables["benchmark_condition"], f"{ex['benchmark']} || {ex['condition']}", 200, global_logit)
        prior = sigmoid(prior_score)
        return {
            "prior_logit": logit(prior),
            "subject_delta": mean_delta(tables["subject"], ex["subject"], 120, global_logit),
            "benchmark_delta": mean_delta(tables["benchmark"], ex["benchmark"], 300, global_logit),
            "condition_delta": mean_delta(tables["condition"], ex["condition"], 300, global_logit),
            "subject_benchmark_delta": mean_delta(tables["subject_benchmark"], f"{ex['subject']} || {ex['benchmark']}", 150, global_logit),
            "benchmark_condition_delta": mean_delta(tables["benchmark_condition"], f"{ex['benchmark']} || {ex['condition']}", 200, global_logit),
            "knn_subject": token_neighbor(token_tables["subject"], f"{ex['subject']}||", toks, prior),
            "knn_family": token_neighbor(token_tables["family"], f"{ex['family']}||", toks, prior),
            "knn_global": token_neighbor(token_tables["global"], "", toks, prior),
            "log_length": math.log1p(word_count) / 6.0,
            "short_item": 1.0 if word_count < 25 else 0.0,
            "long_item": 1.0 if word_count > 180 else 0.0,
            "has_numbers": 1.0 if number_count > 0 else 0.0,
            "number_count": min(5.0, float(number_count)) / 5.0,
            "type_math": 1.0 if any(tok in MATH_MARKERS for tok in tokset) or any(ch in ex["item_text"] for ch in "=+*/^") else 0.0,
            "type_code": 1.0 if any(tok in CODE_MARKERS for tok in tokset) or "```" in ex["item_text"] else 0.0,
            "type_science": 1.0 if any(tok in SCIENCE_MARKERS for tok in tokset) else 0.0,
            "type_medicine": 1.0 if any(tok in MEDICINE_MARKERS for tok in tokset) else 0.0,
            "type_law": 1.0 if any(tok in LAW_MARKERS for tok in tokset) else 0.0,
            "type_visual": 1.0 if any(tok in VISUAL_MARKERS for tok in tokset) else 0.0,
            "type_multiple_choice": 1.0 if option_markers >= 3 or "multiple choice" in text else 0.0,
            "params": params_feature(ex["subject_text"]),
            "release_year": release_year(ex["subject_text"]),
        }

    rows = [(features(ex), ex["y"]) for ex in cached]
    names = sorted(rows[0][0])
    stats = {}
    for name in names:
        vals = [row[name] for row, _ in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        stats[name] = {"mean": mean, "std": math.sqrt(var) or 1.0}
    zrows = []
    for row, y in rows:
        zrows.append(({name: (row[name] - stats[name]["mean"]) / stats[name]["std"] for name in names}, y))
    bias = logit(global_mean)
    weights = {name: 0.0 for name in names}
    rng = random.Random(321)
    for epoch in range(EPOCHS):
        rng.shuffle(zrows)
        for row, y in zrows:
            score = bias + sum(weights[name] * row[name] for name in names)
            pred = sigmoid(score)
            grad = pred - y
            bias -= LR * grad * 0.05
            for name in names:
                weights[name] = weights[name] * (1.0 - LR * L2) - LR * grad * row[name]
    artifact = {
        "version": "v9_tabular",
        "dataset": DATASET_ID,
        "num_rows_used": count,
        "global_mean": global_mean,
        "bias": round(bias, 7),
        "weights": {k: round(v, 7) for k, v in weights.items()},
        "stats": {k: {"mean": round(v["mean"], 7), "std": round(v["std"], 7)} for k, v in stats.items()},
        "tables": tables,
        "tokens": token_tables,
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {count} rows with {len(weights)} features")


if __name__ == "__main__":
    main()
