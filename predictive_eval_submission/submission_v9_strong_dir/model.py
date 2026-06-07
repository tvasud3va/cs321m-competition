"""submission v9 strong tabular feature model

strategy train one logistic model on priors item features metadata and nearest neighbor evidence
hypothesis local item validation supports stronger tabular weighting than the first v9 package
adaptive labels lightly recalibrate same benchmark predictions
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from typing import Any


ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "v9_artifacts.json")
DEFAULT_GLOBAL_MEAN = 0.62
EPS = 1e-4
TOKEN_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to", "what", "which", "with"}
MATH_MARKERS = {"calculate", "equation", "formula", "integer", "probability", "solve", "sum", "triangle", "variable"}
CODE_MARKERS = {"algorithm", "class", "code", "function", "java", "python", "return", "runtime"}
SCIENCE_MARKERS = {"biology", "cell", "chemical", "energy", "force", "gene", "molecule", "physics", "protein", "species"}
MEDICINE_MARKERS = {"clinical", "disease", "doctor", "medical", "patient", "symptom", "treatment"}
LAW_MARKERS = {"case", "court", "law", "legal", "plaintiff", "statute"}
VISUAL_MARKERS = {"diagram", "figure", "image", "plot", "picture", "shown"}


def _clip_probability(value: float) -> float:
    if not math.isfinite(value):
        return DEFAULT_GLOBAL_MEAN
    return min(1.0 - EPS, max(EPS, float(value)))


def _safe_probability(value: float) -> float:
    return min(0.82, max(0.18, _clip_probability(value)))


def _logit(p: float) -> float:
    p = _clip_probability(p)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _tokens(value: Any) -> list[str]:
    toks = TOKEN_RE.findall(_normalize_text(value))
    kept = [tok for tok in toks if len(tok) > 2 and tok not in STOPWORDS]
    return kept[:80]


def _load_artifacts() -> dict[str, Any]:
    if not os.path.exists(ARTIFACT_PATH):
        return {"global_mean": DEFAULT_GLOBAL_MEAN, "weights": {}, "stats": {}, "tables": {}, "tokens": {}}
    with open(ARTIFACT_PATH, "r", encoding="utf-8") as f:
        artifact = json.load(f)
    artifact.setdefault("global_mean", DEFAULT_GLOBAL_MEAN)
    artifact.setdefault("weights", {})
    artifact.setdefault("stats", {})
    artifact.setdefault("tables", {})
    artifact.setdefault("tokens", {})
    return artifact


ARTIFACTS = _load_artifacts()
GLOBAL_MEAN = _clip_probability(float(ARTIFACTS.get("global_mean", DEFAULT_GLOBAL_MEAN)))
GLOBAL_LOGIT = _logit(GLOBAL_MEAN)
WEIGHTS = {str(k): float(v) for k, v in ARTIFACTS.get("weights", {}).items()}
BIAS = float(ARTIFACTS.get("bias", GLOBAL_LOGIT))
STATS = ARTIFACTS.get("stats", {})
TABLES = ARTIFACTS.get("tables", {})
TOKENS = ARTIFACTS.get("tokens", {})


def _row_mean(table: str, key: str) -> tuple[float, int] | None:
    row = TABLES.get(table, {}).get(key)
    if not row:
        return None
    try:
        return _clip_probability(float(row["mean"])), int(row["count"])
    except (KeyError, TypeError, ValueError):
        return None


def _subject_key(input: dict) -> str:
    return _normalize_text(input.get("subject_content"))


def _family_key(input: dict) -> str:
    text = str(input.get("subject_content", ""))
    family = ""
    organization = ""
    for line in text.splitlines():
        lower = line.lower()
        if lower.startswith("family:"):
            family = line.split(":", 1)[1].strip()
        if lower.startswith("organization:"):
            organization = line.split(":", 1)[1].strip()
    return _normalize_text(family or organization or "unknown")


def _params_feature(input: dict) -> float:
    text = str(input.get("subject_content", "")).lower()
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


def _release_year(input: dict) -> float:
    text = str(input.get("subject_content", "")).lower()
    match = re.search(r"(20[0-3]\d)", text)
    if not match:
        return 0.0
    return (float(match.group(1)) - 2020.0) / 8.0


def _mean_delta(table: str, key: str, shrink: int) -> float:
    hit = _row_mean(table, key)
    if hit is None:
        return 0.0
    mean, count = hit
    weight = count / (count + shrink)
    return weight * (_logit(mean) - GLOBAL_LOGIT)


def _token_neighbor(table: str, prefix: str, toks: list[str], prior: float) -> float:
    rows = TOKENS.get(table, {})
    total = 0.0
    weight_total = 0.0
    for tok in toks:
        row = rows.get(f"{prefix}{tok}")
        if not row:
            continue
        try:
            mean = _clip_probability(float(row["mean"]))
            count = int(row["count"])
        except (KeyError, TypeError, ValueError):
            continue
        weight = min(15.0, math.sqrt(count))
        total += weight * mean
        weight_total += weight
    if weight_total <= 0.0:
        return 0.0
    value = (total / weight_total * weight_total + prior * 8.0) / (weight_total + 8.0)
    return _logit(value) - _logit(prior)


def _raw_features(input: dict) -> dict[str, float]:
    subject = _subject_key(input)
    family = _family_key(input)
    benchmark = _normalize_text(input.get("benchmark"))
    condition = _normalize_text(input.get("condition"))
    item = str(input.get("item_content", ""))
    toks = _tokens(item)
    tokset = set(toks)
    text = _normalize_text(item)
    word_count = len(toks)
    number_count = sum(tok.isdigit() for tok in toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    prior_score = GLOBAL_LOGIT
    prior_score += 0.7 * _mean_delta("subject", subject, 120)
    prior_score += 0.5 * _mean_delta("benchmark", benchmark, 300)
    prior_score += 0.4 * _mean_delta("condition", condition, 300)
    prior_score += 0.5 * _mean_delta("subject_benchmark", f"{subject} || {benchmark}", 150)
    prior_score += 0.4 * _mean_delta("benchmark_condition", f"{benchmark} || {condition}", 200)
    prior = _clip_probability(_sigmoid(prior_score))
    feats = {
        "prior_logit": _logit(prior),
        "subject_delta": _mean_delta("subject", subject, 120),
        "benchmark_delta": _mean_delta("benchmark", benchmark, 300),
        "condition_delta": _mean_delta("condition", condition, 300),
        "subject_benchmark_delta": _mean_delta("subject_benchmark", f"{subject} || {benchmark}", 150),
        "benchmark_condition_delta": _mean_delta("benchmark_condition", f"{benchmark} || {condition}", 200),
        "knn_subject": _token_neighbor("subject", f"{subject}||", toks, prior),
        "knn_family": _token_neighbor("family", f"{family}||", toks, prior),
        "knn_global": _token_neighbor("global", "", toks, prior),
        "log_length": math.log1p(word_count) / 6.0,
        "short_item": 1.0 if word_count < 25 else 0.0,
        "long_item": 1.0 if word_count > 180 else 0.0,
        "has_numbers": 1.0 if number_count > 0 else 0.0,
        "number_count": min(5.0, float(number_count)) / 5.0,
        "type_math": 1.0 if any(tok in MATH_MARKERS for tok in tokset) or any(ch in item for ch in "=+*/^") else 0.0,
        "type_code": 1.0 if any(tok in CODE_MARKERS for tok in tokset) or "```" in item else 0.0,
        "type_science": 1.0 if any(tok in SCIENCE_MARKERS for tok in tokset) else 0.0,
        "type_medicine": 1.0 if any(tok in MEDICINE_MARKERS for tok in tokset) else 0.0,
        "type_law": 1.0 if any(tok in LAW_MARKERS for tok in tokset) else 0.0,
        "type_visual": 1.0 if any(tok in VISUAL_MARKERS for tok in tokset) else 0.0,
        "type_multiple_choice": 1.0 if option_markers >= 3 or "multiple choice" in text else 0.0,
        "params": _params_feature(input),
        "release_year": _release_year(input),
    }
    return feats


def _standardized_features(input: dict) -> dict[str, float]:
    raw = _raw_features(input)
    out = {}
    for name, value in raw.items():
        row = STATS.get(name, {})
        mean = float(row.get("mean", 0.0) or 0.0)
        std = float(row.get("std", 1.0) or 1.0)
        if std <= 1e-8:
            std = 1.0
        out[name] = (value - mean) / std
    return out


def _base_prediction(input: dict) -> float:
    if not WEIGHTS:
        return _safe_probability(_sigmoid(_raw_features(input)["prior_logit"]))
    score = BIAS
    for name, value in _standardized_features(input).items():
        score += WEIGHTS.get(name, 0.0) * value
    model_prob = _clip_probability(_sigmoid(score))
    prior_prob = _clip_probability(_sigmoid(_raw_features(input)["prior_logit"]))
    return _safe_probability(0.40 * prior_prob + 0.60 * model_prob)


def _labeled_adjustment(input: dict, labeled: list[dict] | None) -> float | None:
    if not labeled:
        return None
    target_benchmark = _normalize_text(input.get("benchmark"))
    groups: dict[str, list[float]] = defaultdict(list)
    for row in labeled:
        try:
            y = float(row["label"])
        except (KeyError, TypeError, ValueError):
            continue
        y = 1.0 if y >= 0.5 else 0.0
        benchmark = _normalize_text(row.get("benchmark"))
        groups["all"].append(y)
        if benchmark == target_benchmark:
            groups["benchmark"].append(y)
    for name in ("benchmark", "all"):
        ys = groups.get(name, [])
        if len(ys) >= 3:
            return (sum(ys) + 4.0 * DEFAULT_GLOBAL_MEAN) / (len(ys) + 4.0)
    return None


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    base = _base_prediction(input)
    adaptive = _labeled_adjustment(input, labeled)
    if adaptive is None:
        return float(base)
    return float(_safe_probability(0.9 * base + 0.1 * adaptive))
