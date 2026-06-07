"""submission v13 conservative recommender blend

strategy keep the v0 calibrated prior as the anchor
strategy use best scoring submission token neighborhood evidence only as a tiny bounded nudge
hypothesis weak recommender signal may help when it agrees with history but should not disrupt calibration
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
MAX_RECOMMENDER_NUDGE = 0.012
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
    return [tok for tok in toks if len(tok) > 2 and tok not in STOPWORDS][:80]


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


def _v0_prediction(input: dict) -> float:
    item = _normalize_text(input.get("item_content"))
    score = _logit(DEFAULT_GLOBAL_MEAN)
    word_count = len(item.split())
    if word_count > 250:
        score -= 0.08
    elif word_count < 20:
        score += 0.03
    return _clip_probability(_sigmoid(score))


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
    shrunk = (mean * weight_total + prior * 10.0) / (weight_total + 10.0)
    return _clip_probability(shrunk), evidence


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
    if subject_hit is not None and subject_hit[1] >= 12:
        pieces.append((0.55, subject_hit[0]))
    if family_hit is not None and family_hit[1] >= 20:
        pieces.append((0.3, family_hit[0]))
    if global_hit is not None and global_hit[1] >= 35:
        pieces.append((0.15, global_hit[0]))
    if not pieces:
        return None
    weight_total = sum(weight for weight, _ in pieces)
    return _clip_probability(sum(weight * value for weight, value in pieces) / weight_total)


def _bounded_recommender_blend(input: dict) -> float:
    base = _v0_prediction(input)
    rec = _recommender_probability(input, base)
    if rec is None:
        return base
    nudge = max(-MAX_RECOMMENDER_NUDGE, min(MAX_RECOMMENDER_NUDGE, rec - base))
    return _clip_probability(base + nudge)


def _labeled_adjustment(input: dict, labeled: list[dict] | None) -> float | None:
    if not labeled:
        return None
    target_benchmark = _normalize_text(input.get("benchmark"))
    target_condition = _normalize_text(input.get("condition"))
    groups: dict[str, list[float]] = defaultdict(list)
    for row in labeled:
        try:
            y = float(row["label"])
        except (KeyError, TypeError, ValueError):
            continue
        y = 1.0 if y >= 0.5 else 0.0
        benchmark = _normalize_text(row.get("benchmark"))
        condition = _normalize_text(row.get("condition"))
        groups["all"].append(y)
        if benchmark == target_benchmark:
            groups["benchmark"].append(y)
        if benchmark == target_benchmark and condition == target_condition:
            groups["benchmark_condition"].append(y)
    for name in ("benchmark_condition", "benchmark", "all"):
        ys = groups.get(name, [])
        if len(ys) >= 2:
            return (sum(ys) + 2.0) / (len(ys) + 4.0)
    return None


def predict(input: dict, labeled: list[dict] | None = None) -> float:
    base = _bounded_recommender_blend(input)
    adaptive = _labeled_adjustment(input, labeled)
    if adaptive is None:
        return float(base)
    return float(_clip_probability(0.75 * base + 0.25 * adaptive))
