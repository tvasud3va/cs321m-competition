"""train v10 factorization machine artifacts"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download


DATASET_ID = "aims-foundations/measurement-db"
OUT = Path(__file__).parent / "submission" / "v10_fm_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 260_000
MAX_TOKENS = 1500
DIM = 8
EPOCHS = 3
LR = 0.012
L2 = 1e-5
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
    out = []
    used = set()
    for tok in toks:
        if len(tok) <= 2 or tok in STOPWORDS or tok in used:
            continue
        used.add(tok)
        out.append(tok)
        if len(out) >= 30:
            break
    return out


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
    for key, label in (("provider", "Organization"), ("params", "Parameters"), ("release_date", "Released"), ("family", "Family")):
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


def base_features(ex: dict[str, Any], vocab: set[str]) -> dict[str, float]:
    toks = ex["tokens"]
    tokset = set(toks)
    item = ex["item_text"]
    text = normalize(item)
    word_count = len(toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    feats = {
        "bias": 1.0,
        f"subject={ex['subject']}": 1.0,
        f"family={ex['family']}": 1.0,
        f"benchmark={ex['benchmark']}": 1.0,
        f"condition={ex['condition']}": 1.0,
        f"length={min(400, 50 * (word_count // 50))}": 1.0,
    }
    if word_count < 25:
        feats["short"] = 1.0
    if word_count > 180:
        feats["long"] = 1.0
    if any(tok.isdigit() for tok in toks):
        feats["has_numbers"] = 1.0
    if any(tok in MATH_MARKERS for tok in tokset) or any(ch in item for ch in "=+*/^"):
        feats["type=math"] = 1.0
    if any(tok in CODE_MARKERS for tok in tokset) or "```" in item:
        feats["type=code"] = 1.0
    if any(tok in SCIENCE_MARKERS for tok in tokset):
        feats["type=science"] = 1.0
    if any(tok in MEDICINE_MARKERS for tok in tokset):
        feats["type=medicine"] = 1.0
    if any(tok in LAW_MARKERS for tok in tokset):
        feats["type=law"] = 1.0
    if any(tok in VISUAL_MARKERS for tok in tokset):
        feats["type=visual"] = 1.0
    if option_markers >= 3 or "multiple choice" in text:
        feats["type=multiple_choice"] = 1.0
    for tok in toks:
        name = f"token={tok}"
        if name in vocab:
            feats[name] = 1.0
    return feats


def score(feats: dict[str, float], bias: float, linear: dict[str, float], factors: dict[str, list[float]]) -> float:
    s = bias + sum(linear.get(name, 0.0) * value for name, value in feats.items())
    for k in range(DIM):
        summed = 0.0
        squared = 0.0
        for name, value in feats.items():
            vec = factors.get(name)
            if vec is None:
                continue
            xv = vec[k] * value
            summed += xv
            squared += xv * xv
        s += 0.5 * (summed * summed - squared)
    return s


def main() -> None:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(name for name in repo_files if name.endswith(".parquet") and name not in REGISTRY_FILES and not name.endswith("_traces.parquet"))
    items = pd.read_parquet(hf_hub_download(DATASET_ID, "items.parquet", repo_type="dataset")).fillna("").to_dict("records")
    subjects = pd.read_parquet(hf_hub_download(DATASET_ID, "subjects.parquet", repo_type="dataset")).fillna("").to_dict("records")
    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}
    examples = []
    counts = Counter()
    total = 0.0
    for filename in response_files:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        for row in pd.read_parquet(path).fillna("").to_dict("records"):
            y = label_value(row)
            if y is None:
                continue
            item = items_by_id.get(row.get("item_id"), {})
            subject = subjects_by_id.get(row.get("subject_id"), {})
            toks = tokens(item.get("content") or "")
            counts.update(toks)
            examples.append({
                "subject": normalize(render_subject_content(subject, str(row.get("subject_id") or ""))),
                "family": family_key(subject),
                "benchmark": normalize(row.get("benchmark_id") or ""),
                "condition": normalize(row.get("test_condition") or "none"),
                "item_text": str(item.get("content") or ""),
                "tokens": toks,
                "y": y,
            })
            total += y
            if len(examples) >= MAX_ROWS:
                break
        if len(examples) >= MAX_ROWS:
            break
    vocab = {f"token={tok}" for tok, _ in counts.most_common(MAX_TOKENS)}
    rows = [(base_features(ex, vocab), ex["y"]) for ex in examples]
    rng = random.Random(321)
    feature_names = sorted({name for feats, _ in rows for name in feats})
    bias = logit(total / max(1, len(examples)))
    linear = {name: 0.0 for name in feature_names}
    factors = {name: [rng.uniform(-0.01, 0.01) for _ in range(DIM)] for name in feature_names}
    for epoch in range(EPOCHS):
        rng.shuffle(rows)
        for feats, y in rows:
            pred = sigmoid(score(feats, bias, linear, factors))
            grad = pred - y
            bias -= LR * grad * 0.05
            for name, value in feats.items():
                linear[name] = linear[name] * (1.0 - LR * L2) - LR * grad * value
            sums = [0.0] * DIM
            for name, value in feats.items():
                vec = factors[name]
                for k in range(DIM):
                    sums[k] += vec[k] * value
            for name, value in feats.items():
                vec = factors[name]
                for k in range(DIM):
                    grad_v = grad * value * (sums[k] - vec[k] * value)
                    vec[k] = vec[k] * (1.0 - LR * L2) - LR * grad_v
    artifact = {
        "version": "v10_fm",
        "num_rows_used": len(examples),
        "bias": round(bias, 7),
        "vocab": sorted(vocab),
        "linear": {k: round(v, 7) for k, v in linear.items() if abs(v) >= 0.001},
        "factors": {k: [round(x, 7) for x in v] for k, v in factors.items() if k in linear or k in vocab or abs(linear.get(k, 0.0)) >= 0.001},
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} with {len(feature_names)} features")


if __name__ == "__main__":
    main()
