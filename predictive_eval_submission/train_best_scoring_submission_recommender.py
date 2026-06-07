"""train best scoring submission recommender evidence artifacts"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "best_scoring_submission_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 300_000
MAX_TOKENS = 6000
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "which",
    "with",
}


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


def table(rows: dict[str, list[float]], min_count: int) -> dict[str, dict[str, float | int]]:
    return {
        key: {"mean": s / n, "count": n}
        for key, (s, n) in rows.items()
        if n >= min_count
    }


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
    token_counts: Counter[str] = Counter()
    cached_rows = []
    count = 0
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
            item_tokens = tokens(item.get("content") or "")
            for tok in item_tokens:
                token_counts[tok] += 1
            subject_key = normalize(render_subject_content(subject, str(row.get("subject_id") or "")))
            fam = family_key(subject)
            cached_rows.append((subject_key, fam, item_tokens, y))
            count += 1
            total += y
            if count >= MAX_ROWS:
                break
        if count >= MAX_ROWS:
            break
    vocab = {tok for tok, _ in token_counts.most_common(MAX_TOKENS)}
    subject_mean: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    family_mean: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    global_token: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    subject_token: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    family_token: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    for subject_key, fam, item_tokens, y in cached_rows:
        add(subject_mean, subject_key, y)
        add(family_mean, fam, y)
        for tok in item_tokens:
            if tok not in vocab:
                continue
            add(global_token, tok, y)
            add(subject_token, f"{subject_key}||{tok}", y)
            add(family_token, f"{fam}||{tok}", y)
    artifact = {
        "version": "best_scoring_submission_recommender",
        "dataset": DATASET_ID,
        "num_rows_used": count,
        "global_mean": total / max(1, count),
        "subject_mean": table(subject_mean, 5),
        "family_mean": table(family_mean, 10),
        "global_token": table(global_token, 25),
        "subject_token": table(subject_token, 3),
        "family_token": table(family_token, 5),
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {count} rows with {len(artifact['global_token'])} global tokens")


if __name__ == "__main__":
    main()
