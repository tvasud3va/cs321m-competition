"""submission v11 ability demand matching

strategy compare model skill profile to graded item demand profile
hypothesis bottleneck skill gaps explain cold start failures better than flat difficulty
adaptive labels lightly recalibrate same benchmark predictions
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from typing import Any


ARTIFACT_PATH = os.path.join(os.path.dirname(__file__), "v11_demand_artifacts.json")
DEFAULT_GLOBAL_MEAN = 0.62
EPS = 1e-4
TOKEN_RE = re.compile(r"[a-z0-9_]+")
SKILLS = ("knowledge", "math", "logic", "multistep", "code", "symbolic", "long_context", "instruction", "format", "visual", "social", "ambiguity", "domain")
MATH_MARKERS = {"calculate", "equation", "formula", "integer", "probability", "solve", "sum", "triangle", "variable", "percent", "ratio"}
CODE_MARKERS = {"algorithm", "class", "code", "function", "java", "python", "return", "runtime", "program"}
LOGIC_MARKERS = {"assume", "deduce", "implies", "logic", "necessarily", "premise", "therefore", "valid"}
MULTISTEP_MARKERS = {"explain", "derive", "prove", "step", "steps", "reasoning", "analyze"}
INSTRUCTION_MARKERS = {"exactly", "format", "only", "respond", "answer", "output", "choose"}
VISUAL_MARKERS = {"diagram", "figure", "image", "plot", "picture", "shown", "chart", "table"}
SOCIAL_MARKERS = {"person", "people", "emotion", "social", "conversation", "belief", "intention"}
DOMAIN_MARKERS = {"biology", "chemical", "clinical", "court", "disease", "gene", "legal", "medical", "molecule", "physics", "statute"}
AMBIGUITY_MARKERS = {"ambiguous", "except", "not", "least", "false", "trick", "cannot", "unknown"}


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
    return TOKEN_RE.findall(_normalize_text(value))[:220]


def _load_artifacts() -> dict[str, Any]:
    if not os.path.exists(ARTIFACT_PATH):
        return {"global_mean": DEFAULT_GLOBAL_MEAN, "tables": {}, "skill_model": {}, "weights": {}}
    with open(ARTIFACT_PATH, "r", encoding="utf-8") as f:
        artifact = json.load(f)
    artifact.setdefault("global_mean", DEFAULT_GLOBAL_MEAN)
    artifact.setdefault("tables", {})
    artifact.setdefault("skill_model", {})
    artifact.setdefault("weights", {})
    return artifact


ARTIFACTS = _load_artifacts()
GLOBAL_MEAN = _clip_probability(float(ARTIFACTS.get("global_mean", DEFAULT_GLOBAL_MEAN)))
GLOBAL_LOGIT = _logit(GLOBAL_MEAN)
TABLES = ARTIFACTS.get("tables", {})
SKILL_MODEL = ARTIFACTS.get("skill_model", {})
SUBJECT_SKILLS = {
    str(subject): {str(skill): float(value) for skill, value in rows.items()}
    for subject, rows in SKILL_MODEL.get("subject_skills", {}).items()
}
FAMILY_SKILLS = {
    str(family): {str(skill): float(value) for skill, value in rows.items()}
    for family, rows in SKILL_MODEL.get("family_skills", {}).items()
}
WEIGHTS = {str(k): float(v) for k, v in ARTIFACTS.get("weights", {}).items()}
BIAS = float(ARTIFACTS.get("bias", GLOBAL_LOGIT))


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


def _demand_vector(item: str) -> dict[str, float]:
    toks = _tokens(item)
    tokset = set(toks)
    text = _normalize_text(item)
    word_count = len(toks)
    number_count = sum(tok.isdigit() for tok in toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    demand = {skill: 0.15 for skill in SKILLS}
    demand["knowledge"] = 0.45
    demand["instruction"] = 0.35
    if word_count > 80:
        demand["long_context"] += min(0.55, word_count / 450.0)
        demand["multistep"] += 0.15
    if number_count > 0 or any(tok in MATH_MARKERS for tok in tokset) or any(ch in item for ch in "=+*/^"):
        demand["math"] += 0.65
        demand["symbolic"] += 0.45
    if any(tok in CODE_MARKERS for tok in tokset) or "```" in item:
        demand["code"] += 0.75
        demand["symbolic"] += 0.25
        demand["format"] += 0.2
    if any(tok in LOGIC_MARKERS for tok in tokset):
        demand["logic"] += 0.65
        demand["multistep"] += 0.25
    if any(tok in MULTISTEP_MARKERS for tok in tokset):
        demand["multistep"] += 0.45
    if any(tok in INSTRUCTION_MARKERS for tok in tokset):
        demand["instruction"] += 0.4
    if option_markers >= 3 or "multiple choice" in text:
        demand["format"] += 0.35
        demand["instruction"] += 0.15
    if any(tok in VISUAL_MARKERS for tok in tokset) or "|" in item:
        demand["visual"] += 0.65
    if any(tok in SOCIAL_MARKERS for tok in tokset):
        demand["social"] += 0.6
    if any(tok in DOMAIN_MARKERS for tok in tokset):
        demand["domain"] += 0.65
        demand["knowledge"] += 0.2
    if any(tok in AMBIGUITY_MARKERS for tok in tokset):
        demand["ambiguity"] += 0.55
        demand["instruction"] += 0.15
    return {skill: min(1.0, max(0.0, value)) for skill, value in demand.items()}


def _row_mean(table: str, key: str) -> tuple[float, int] | None:
    row = TABLES.get(table, {}).get(key)
    if not row:
        return None
    try:
        return _clip_probability(float(row["mean"])), int(row["count"])
    except (KeyError, TypeError, ValueError):
        return None


def _mean_delta(table: str, key: str, shrink: int) -> float:
    hit = _row_mean(table, key)
    if hit is None:
        return 0.0
    mean, count = hit
    return count / (count + shrink) * (_logit(mean) - GLOBAL_LOGIT)


def _subject_ability(input: dict) -> dict[str, float]:
    subject = _normalize_text(input.get("subject_content"))
    family = _family_key(input)
    subject_profile = SUBJECT_SKILLS.get(subject, {})
    family_profile = FAMILY_SKILLS.get(family, {})
    out = {}
    for skill in SKILLS:
        subject_value = subject_profile.get(skill)
        family_value = family_profile.get(skill)
        if subject_value is not None and family_value is not None:
            out[skill] = 0.75 * subject_value + 0.25 * family_value
        elif subject_value is not None:
            out[skill] = subject_value
        elif family_value is not None:
            out[skill] = family_value
        else:
            out[skill] = 0.5
    return out


def _features(input: dict) -> dict[str, float]:
    subject = _normalize_text(input.get("subject_content"))
    benchmark = _normalize_text(input.get("benchmark"))
    condition = _normalize_text(input.get("condition"))
    demand = _demand_vector(str(input.get("item_content", "")))
    ability = _subject_ability(input)
    gaps = {skill: ability[skill] - demand[skill] for skill in SKILLS}
    weighted_gap = sum(demand[skill] * gaps[skill] for skill in SKILLS) / max(0.1, sum(demand.values()))
    dot = sum(demand[skill] * ability[skill] for skill in SKILLS) / max(0.1, sum(demand.values()))
    min_gap = min(gaps.values())
    exceeded = sum(1.0 for skill in SKILLS if demand[skill] > ability[skill] + 0.05) / len(SKILLS)
    score = GLOBAL_LOGIT
    score += 0.6 * _mean_delta("subject", subject, 120)
    score += 0.4 * _mean_delta("benchmark", benchmark, 300)
    score += 0.35 * _mean_delta("condition", condition, 300)
    score += 0.45 * _mean_delta("subject_benchmark", f"{subject} || {benchmark}", 150)
    score += 0.35 * _mean_delta("benchmark_condition", f"{benchmark} || {condition}", 200)
    feats = {
        "prior_logit": score,
        "weighted_gap": weighted_gap,
        "dot": dot,
        "min_gap": min_gap,
        "exceeded": exceeded,
        "demand_total": sum(demand.values()) / len(SKILLS),
    }
    for skill in SKILLS:
        feats[f"demand_{skill}"] = demand[skill]
        feats[f"ability_{skill}"] = ability[skill]
        feats[f"gap_{skill}"] = gaps[skill]
    return feats


def _base_prediction(input: dict) -> float:
    feats = _features(input)
    if not WEIGHTS:
        return _safe_probability(_sigmoid(feats["prior_logit"]))
    score = BIAS
    for name, value in feats.items():
        score += WEIGHTS.get(name, 0.0) * value
    model_prob = _clip_probability(_sigmoid(score))
    prior_prob = _clip_probability(_sigmoid(feats["prior_logit"]))
    return _safe_probability(0.55 * prior_prob + 0.45 * model_prob)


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
