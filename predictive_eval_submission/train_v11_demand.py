"""train v11 ability demand matching artifacts"""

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
OUT = Path(__file__).parent / "submission" / "v11_demand_artifacts.json"
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 300_000
EPOCHS = 6
LR = 0.02
L2 = 5e-4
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


def normalize(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def tokens(value: Any) -> list[str]:
    return TOKEN_RE.findall(normalize(value))[:220]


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


def demand_vector(item: str) -> dict[str, float]:
    toks = tokens(item)
    tokset = set(toks)
    text = normalize(item)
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


def add(stats: dict[str, list[float]], key: str, y: float) -> None:
    stats[key][0] += y
    stats[key][1] += 1


def table(rows: dict[str, list[float]], min_count: int) -> dict[str, dict[str, float | int]]:
    return {k: {"mean": s / n, "count": n} for k, (s, n) in rows.items() if n >= min_count}


def shrunk(total: float, count: int, prior: float, strength: float) -> float:
    return (total + prior * strength) / (count + strength)


def main() -> None:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(name for name in repo_files if name.endswith(".parquet") and name not in REGISTRY_FILES and not name.endswith("_traces.parquet"))
    items = pd.read_parquet(hf_hub_download(DATASET_ID, "items.parquet", repo_type="dataset")).fillna("").to_dict("records")
    subjects = pd.read_parquet(hf_hub_download(DATASET_ID, "subjects.parquet", repo_type="dataset")).fillna("").to_dict("records")
    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}
    rows = []
    stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    subject_skill: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    family_skill: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    total = 0.0
    for filename in response_files:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        for row in pd.read_parquet(path).fillna("").to_dict("records"):
            y = label_value(row)
            if y is None:
                continue
            item = items_by_id.get(row.get("item_id"), {})
            subject = subjects_by_id.get(row.get("subject_id"), {})
            subject_text = render_subject_content(subject, str(row.get("subject_id") or ""))
            subject_key = normalize(subject_text)
            family = family_key(subject)
            benchmark = normalize(row.get("benchmark_id") or "")
            condition = normalize(row.get("test_condition") or "none")
            demand = demand_vector(str(item.get("content") or ""))
            add(stats["subject"], subject_key, y)
            add(stats["benchmark"], benchmark, y)
            add(stats["condition"], condition, y)
            add(stats["subject_benchmark"], f"{subject_key} || {benchmark}", y)
            add(stats["benchmark_condition"], f"{benchmark} || {condition}", y)
            for skill, d in demand.items():
                if d >= 0.45:
                    subject_skill[subject_key][skill][0] += y
                    subject_skill[subject_key][skill][1] += 1
                    family_skill[family][skill][0] += y
                    family_skill[family][skill][1] += 1
            rows.append({"subject": subject_key, "family": family, "benchmark": benchmark, "condition": condition, "demand": demand, "y": y})
            total += y
            if len(rows) >= MAX_ROWS:
                break
        if len(rows) >= MAX_ROWS:
            break
    global_mean = total / max(1, len(rows))
    global_logit = logit(global_mean)
    subject_profiles = {}
    for subject, skills in subject_skill.items():
        subject_profiles[subject] = {skill: shrunk(skills.get(skill, [0.0, 0])[0], skills.get(skill, [0.0, 0])[1], global_mean, 35.0) for skill in SKILLS}
    family_profiles = {}
    for family, skills in family_skill.items():
        family_profiles[family] = {skill: shrunk(skills.get(skill, [0.0, 0])[0], skills.get(skill, [0.0, 0])[1], global_mean, 60.0) for skill in SKILLS}
    tables = {k: table(v, 3) for k, v in stats.items()}

    def delta(name: str, key: str, shrink: int) -> float:
        row = tables.get(name, {}).get(key)
        if not row:
            return 0.0
        return int(row["count"]) / (int(row["count"]) + shrink) * (logit(float(row["mean"])) - global_logit)

    def profile(subject: str, family: str) -> dict[str, float]:
        sp = subject_profiles.get(subject, {})
        fp = family_profiles.get(family, {})
        return {skill: 0.75 * sp.get(skill, global_mean) + 0.25 * fp.get(skill, global_mean) for skill in SKILLS}

    def feats(row: dict[str, Any]) -> dict[str, float]:
        ability = profile(row["subject"], row["family"])
        demand = row["demand"]
        gaps = {skill: ability[skill] - demand[skill] for skill in SKILLS}
        prior = global_logit
        prior += 0.6 * delta("subject", row["subject"], 120)
        prior += 0.4 * delta("benchmark", row["benchmark"], 300)
        prior += 0.35 * delta("condition", row["condition"], 300)
        prior += 0.45 * delta("subject_benchmark", f"{row['subject']} || {row['benchmark']}", 150)
        prior += 0.35 * delta("benchmark_condition", f"{row['benchmark']} || {row['condition']}", 200)
        out = {
            "prior_logit": prior,
            "weighted_gap": sum(demand[s] * gaps[s] for s in SKILLS) / max(0.1, sum(demand.values())),
            "dot": sum(demand[s] * ability[s] for s in SKILLS) / max(0.1, sum(demand.values())),
            "min_gap": min(gaps.values()),
            "exceeded": sum(1.0 for s in SKILLS if demand[s] > ability[s] + 0.05) / len(SKILLS),
            "demand_total": sum(demand.values()) / len(SKILLS),
        }
        for skill in SKILLS:
            out[f"demand_{skill}"] = demand[skill]
            out[f"ability_{skill}"] = ability[skill]
            out[f"gap_{skill}"] = gaps[skill]
        return out

    train = [(feats(row), row["y"]) for row in rows]
    names = sorted(train[0][0])
    bias = global_logit
    weights = {name: 0.0 for name in names}
    rng = random.Random(321)
    for epoch in range(EPOCHS):
        rng.shuffle(train)
        for f, y in train:
            score = bias + sum(weights[name] * f[name] for name in names)
            pred = sigmoid(score)
            grad = pred - y
            bias -= LR * grad * 0.05
            for name in names:
                weights[name] = weights[name] * (1.0 - LR * L2) - LR * grad * f[name]
    artifact = {
        "version": "v11_demand",
        "global_mean": global_mean,
        "bias": round(bias, 7),
        "weights": {k: round(v, 7) for k, v in weights.items()},
        "tables": tables,
        "skill_model": {
            "subject_skills": {s: {k: round(v, 7) for k, v in prof.items()} for s, prof in subject_profiles.items()},
            "family_skills": {s: {k: round(v, 7) for k, v in prof.items()} for s, prof in family_profiles.items()},
        },
    }
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} from {len(rows)} rows")


if __name__ == "__main__":
    main()
