"""submission best scoring submission recommender evidence model

strategy use similar item history for same subject same family and global neighbors
hypothesis local response history around similar items beats broad ability features
adaptive labels lightly recalibrate same benchmark predictions
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from typing import Any


ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "best_scoring_submission_artifacts.json")
DEFAULT_GLOBAL_MEAN = 0.62
EPS = 1e-4
TOKEN_RE = re.compile(r"[a-z0-9_]+")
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


def _clip_probability(value: float) -> float:
    if not math.isfinite(value):
        return DEFAULT_GLOBAL_MEAN
    return min(1.0 - EPS, max(EPS, float(value)))


def _safe_probability(value: float) -> float:
    return min(0.82, max(0.20, _clip_probability(value)))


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
        return {
            "global_mean": DEFAULT_GLOBAL_MEAN,
            "subject_mean": {},
            "family_mean": {},
            "global_token": {},
            "subject_token": {},
            "family_token": {},
        }
    with open(ARTIFACT_PATH, "r", encoding="utf-8") as f:
        artifact = json.load(f)
    artifact.setdefault("global_mean", DEFAULT_GLOBAL_MEAN)
    artifact.setdefault("subject_mean", {})
    artifact.setdefault("family_mean", {})
    artifact.setdefault("global_token", {})
    artifact.setdefault("subject_token", {})
    artifact.setdefault("family_token", {})
    return artifact


ARTIFACTS = _load_artifacts()
GLOBAL_MEAN = _clip_probability(float(ARTIFACTS.get("global_mean", DEFAULT_GLOBAL_MEAN)))
SUBJECT_MEAN = ARTIFACTS.get("subject_mean", {})
FAMILY_MEAN = ARTIFACTS.get("family_mean", {})
GLOBAL_TOKEN = ARTIFACTS.get("global_token", {})
SUBJECT_TOKEN = ARTIFACTS.get("subject_token", {})
FAMILY_TOKEN = ARTIFACTS.get("family_token", {})


def _row_mean(row: Any) -> tuple[float, int] | None:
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


def _prior(input: dict) -> float:
    score = _logit(DEFAULT_GLOBAL_MEAN)
    subject_hit = _row_mean(SUBJECT_MEAN.get(_subject_key(input)))
    family_hit = _row_mean(FAMILY_MEAN.get(_family_key(input)))
    if subject_hit is not None:
        mean, count = subject_hit
        weight = 0.35 * count / (count + 120)
        score += weight * (_logit(mean) - _logit(DEFAULT_GLOBAL_MEAN))
    if family_hit is not None:
        mean, count = family_hit
        weight = 0.2 * count / (count + 200)
        score += weight * (_logit(mean) - _logit(DEFAULT_GLOBAL_MEAN))
    word_count = len(str(input.get("item_content", "")).split())
    if word_count > 250:
        score -= 0.08
    elif word_count < 20:
        score += 0.03
    return _safe_probability(_sigmoid(score))


def _token_average(table: dict, prefix: str, tokens: list[str], prior: float) -> tuple[float, int] | None:
    total = 0.0
    weight_total = 0.0
    evidence = 0
    for token in tokens:
        row = _row_mean(table.get(f"{prefix}{token}"))
        if row is None:
            continue
        mean, count = row
        weight = min(20.0, math.sqrt(count))
        total += weight * mean
        weight_total += weight
        evidence += count
    if weight_total <= 0.0:
        return None
    mean = total / weight_total
    shrunk = (mean * weight_total + prior * 8.0) / (weight_total + 8.0)
    return _safe_probability(shrunk), evidence


def _recommender_probability(input: dict, base: float) -> float | None:
    tokens = _tokens(input.get("item_content", ""))
    if not tokens:
        return None
    subject = _subject_key(input)
    family = _family_key(input)
    subject_hit = _token_average(SUBJECT_TOKEN, f"{subject}||", tokens, base)
    family_hit = _token_average(FAMILY_TOKEN, f"{family}||", tokens, base)
    global_hit = _token_average(GLOBAL_TOKEN, "", tokens, base)
    pieces = []
    if subject_hit is not None and subject_hit[1] >= 8:
        pieces.append((0.5, subject_hit[0]))
    if family_hit is not None and family_hit[1] >= 12:
        pieces.append((0.3, family_hit[0]))
    if global_hit is not None and global_hit[1] >= 20:
        pieces.append((0.2, global_hit[0]))
    if not pieces:
        return None
    weight_total = sum(weight for weight, _ in pieces)
    return _safe_probability(sum(weight * value for weight, value in pieces) / weight_total)


def _base_prediction(input: dict) -> float:
    base = _prior(input)
    rec = _recommender_probability(input, base)
    if rec is None:
        return base
    if abs(rec - base) < 0.015:
        return _safe_probability(0.95 * base + 0.05 * rec)
    return _safe_probability(0.82 * base + 0.18 * rec)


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
