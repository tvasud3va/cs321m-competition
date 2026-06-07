"""local item cold start validation for the predictive evaluation challenge"""

from __future__ import annotations

import hashlib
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
REGISTRY_FILES = {"subjects.parquet", "items.parquet", "benchmarks.parquet"}
TOKEN_RE = re.compile(r"[a-z0-9_]+")
MAX_ROWS = 220_000
VAL_FRACTION = 0.2
MAX_TOKENS = 2000
EPOCHS = 5
LR = 0.025
L2 = 5e-4
FM_DIM = 6
FM_EPOCHS = 2
FM_LR = 0.01
DEMAND_EPOCHS = 4
DEMAND_LR = 0.02
OUT = Path(__file__).parent / "validation_results.json"
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "to", "what", "which", "with"}
MATH_MARKERS = {"calculate", "equation", "formula", "integer", "probability", "solve", "sum", "triangle", "variable"}
CODE_MARKERS = {"algorithm", "class", "code", "function", "java", "python", "return", "runtime"}
SCIENCE_MARKERS = {"biology", "cell", "chemical", "energy", "force", "gene", "molecule", "physics", "protein", "species"}
MEDICINE_MARKERS = {"clinical", "disease", "doctor", "medical", "patient", "symptom", "treatment"}
LAW_MARKERS = {"case", "court", "law", "legal", "plaintiff", "statute"}
VISUAL_MARKERS = {"diagram", "figure", "image", "plot", "picture", "shown"}
DEMAND_SKILLS = ("knowledge", "math", "logic", "multistep", "code", "symbolic", "long_context", "instruction", "format", "visual", "social", "ambiguity", "domain")
LOGIC_MARKERS = {"assume", "deduce", "implies", "logic", "necessarily", "premise", "therefore", "valid"}
MULTISTEP_MARKERS = {"explain", "derive", "prove", "step", "steps", "reasoning", "analyze"}
INSTRUCTION_MARKERS = {"exactly", "format", "only", "respond", "answer", "output", "choose"}
SOCIAL_MARKERS = {"person", "people", "emotion", "social", "conversation", "belief", "intention"}
DOMAIN_MARKERS = {"biology", "chemical", "clinical", "court", "disease", "gene", "legal", "medical", "molecule", "physics", "statute"}
AMBIGUITY_MARKERS = {"ambiguous", "except", "not", "least", "false", "trick", "cannot", "unknown"}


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
        if len(out) >= 80:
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


def clip(p: float) -> float:
    return min(0.999999, max(0.000001, p))


def safe(p: float) -> float:
    return min(0.82, max(0.18, clip(p)))


def log_loss(rows: list[tuple[float, float]]) -> float:
    total = 0.0
    for y, p in rows:
        p = clip(p)
        total += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
    return total / max(1, len(rows))


def neg_log_loss(rows: list[tuple[float, float]]) -> float:
    return -log_loss(rows)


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


def is_validation_item(item_id: str) -> bool:
    digest = hashlib.blake2b(str(item_id).encode("utf-8"), digest_size=4).hexdigest()
    bucket = int(digest, 16) / float(16**8)
    return bucket < VAL_FRACTION


def add(stats: dict[str, list[float]], key: str, y: float) -> None:
    stats[key][0] += y
    stats[key][1] += 1


def make_table(rows: dict[str, list[float]], min_count: int) -> dict[str, dict[str, float | int]]:
    return {key: {"mean": s / n, "count": n} for key, (s, n) in rows.items() if n >= min_count}


def table_delta(table: dict[str, dict[str, float | int]], key: str, shrink: int, global_logit: float) -> float:
    row = table.get(key)
    if not row:
        return 0.0
    mean = float(row["mean"])
    count = int(row["count"])
    return count / (count + shrink) * (logit(mean) - global_logit)


def token_neighbor(table: dict[str, dict[str, float | int]], prefix: str, toks: list[str], prior: float) -> float:
    total = 0.0
    weight_total = 0.0
    for tok in toks:
        row = table.get(f"{prefix}{tok}")
        if not row:
            continue
        mean = float(row["mean"])
        count = int(row["count"])
        weight = min(15.0, math.sqrt(count))
        total += weight * mean
        weight_total += weight
    if weight_total <= 0.0:
        return 0.0
    p = (total / weight_total * weight_total + prior * 8.0) / (weight_total + 8.0)
    return logit(p) - logit(prior)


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


def load_rows() -> list[dict[str, Any]]:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=DATASET_ID, repo_type="dataset")
    response_files = sorted(name for name in repo_files if name.endswith(".parquet") and name not in REGISTRY_FILES and not name.endswith("_traces.parquet"))
    items = pd.read_parquet(hf_hub_download(DATASET_ID, "items.parquet", repo_type="dataset")).fillna("").to_dict("records")
    subjects = pd.read_parquet(hf_hub_download(DATASET_ID, "subjects.parquet", repo_type="dataset")).fillna("").to_dict("records")
    items_by_id = {row["item_id"]: row for row in items}
    subjects_by_id = {row["subject_id"]: row for row in subjects}
    rows = []
    for filename in response_files:
        path = hf_hub_download(DATASET_ID, filename, repo_type="dataset")
        for row in pd.read_parquet(path).fillna("").to_dict("records"):
            y = label_value(row)
            if y is None:
                continue
            item = items_by_id.get(row.get("item_id"), {})
            subject = subjects_by_id.get(row.get("subject_id"), {})
            subject_text = render_subject_content(subject, str(row.get("subject_id") or ""))
            item_text = str(item.get("content") or "")
            rows.append({
                "item_id": str(row.get("item_id") or ""),
                "subject": normalize(subject_text),
                "family": family_key(subject),
                "benchmark": normalize(row.get("benchmark_id") or ""),
                "condition": normalize(row.get("test_condition") or "none"),
                "subject_text": subject_text,
                "item_text": item_text,
                "tokens": tokens(item_text),
                "y": y,
            })
            if len(rows) >= MAX_ROWS:
                return rows
    return rows


def build_artifacts(train: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(row["y"] for row in train)
    global_mean = total / max(1, len(train))
    token_counts = Counter(tok for row in train for tok in row["tokens"])
    vocab = {tok for tok, _ in token_counts.most_common(MAX_TOKENS)}
    tables_raw: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    tokens_raw: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for row in train:
        y = row["y"]
        add(tables_raw["subject"], row["subject"], y)
        add(tables_raw["family"], row["family"], y)
        add(tables_raw["benchmark"], row["benchmark"], y)
        add(tables_raw["condition"], row["condition"], y)
        add(tables_raw["subject_benchmark"], f"{row['subject']} || {row['benchmark']}", y)
        add(tables_raw["benchmark_condition"], f"{row['benchmark']} || {row['condition']}", y)
        for tok in row["tokens"]:
            if tok not in vocab:
                continue
            add(tokens_raw["global"], tok, y)
            add(tokens_raw["subject"], f"{row['subject']}||{tok}", y)
            add(tokens_raw["family"], f"{row['family']}||{tok}", y)
    return {
        "global_mean": global_mean,
        "tables": {
            "subject": make_table(tables_raw["subject"], 5),
            "family": make_table(tables_raw["family"], 10),
            "benchmark": make_table(tables_raw["benchmark"], 5),
            "condition": make_table(tables_raw["condition"], 5),
            "subject_benchmark": make_table(tables_raw["subject_benchmark"], 3),
            "benchmark_condition": make_table(tables_raw["benchmark_condition"], 3),
        },
        "tokens": {
            "global": make_table(tokens_raw["global"], 30),
            "subject": make_table(tokens_raw["subject"], 6),
            "family": make_table(tokens_raw["family"], 10),
        },
    }


def raw_features(row: dict[str, Any], art: dict[str, Any]) -> dict[str, float]:
    global_mean = art["global_mean"]
    global_logit = logit(global_mean)
    tables = art["tables"]
    token_tables = art["tokens"]
    toks = row["tokens"]
    tokset = set(toks)
    text = normalize(row["item_text"])
    word_count = len(toks)
    number_count = sum(tok.isdigit() for tok in toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    prior_score = global_logit
    prior_score += 0.7 * table_delta(tables["subject"], row["subject"], 120, global_logit)
    prior_score += 0.5 * table_delta(tables["benchmark"], row["benchmark"], 300, global_logit)
    prior_score += 0.4 * table_delta(tables["condition"], row["condition"], 300, global_logit)
    prior_score += 0.5 * table_delta(tables["subject_benchmark"], f"{row['subject']} || {row['benchmark']}", 150, global_logit)
    prior_score += 0.4 * table_delta(tables["benchmark_condition"], f"{row['benchmark']} || {row['condition']}", 200, global_logit)
    prior = sigmoid(prior_score)
    return {
        "prior_logit": logit(prior),
        "subject_delta": table_delta(tables["subject"], row["subject"], 120, global_logit),
        "benchmark_delta": table_delta(tables["benchmark"], row["benchmark"], 300, global_logit),
        "condition_delta": table_delta(tables["condition"], row["condition"], 300, global_logit),
        "subject_benchmark_delta": table_delta(tables["subject_benchmark"], f"{row['subject']} || {row['benchmark']}", 150, global_logit),
        "benchmark_condition_delta": table_delta(tables["benchmark_condition"], f"{row['benchmark']} || {row['condition']}", 200, global_logit),
        "knn_subject": token_neighbor(token_tables["subject"], f"{row['subject']}||", toks, prior),
        "knn_family": token_neighbor(token_tables["family"], f"{row['family']}||", toks, prior),
        "knn_global": token_neighbor(token_tables["global"], "", toks, prior),
        "log_length": math.log1p(word_count) / 6.0,
        "short_item": 1.0 if word_count < 25 else 0.0,
        "long_item": 1.0 if word_count > 180 else 0.0,
        "has_numbers": 1.0 if number_count > 0 else 0.0,
        "number_count": min(5.0, float(number_count)) / 5.0,
        "type_math": 1.0 if any(tok in MATH_MARKERS for tok in tokset) or any(ch in row["item_text"] for ch in "=+*/^") else 0.0,
        "type_code": 1.0 if any(tok in CODE_MARKERS for tok in tokset) or "```" in row["item_text"] else 0.0,
        "type_science": 1.0 if any(tok in SCIENCE_MARKERS for tok in tokset) else 0.0,
        "type_medicine": 1.0 if any(tok in MEDICINE_MARKERS for tok in tokset) else 0.0,
        "type_law": 1.0 if any(tok in LAW_MARKERS for tok in tokset) else 0.0,
        "type_visual": 1.0 if any(tok in VISUAL_MARKERS for tok in tokset) else 0.0,
        "type_multiple_choice": 1.0 if option_markers >= 3 or "multiple choice" in text else 0.0,
        "params": params_feature(row["subject_text"]),
        "release_year": release_year(row["subject_text"]),
    }


def fm_features(row: dict[str, Any], vocab: set[str]) -> dict[str, float]:
    toks = row["tokens"]
    tokset = set(toks)
    item = row["item_text"]
    text = normalize(item)
    word_count = len(toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    feats = {
        "bias": 1.0,
        f"subject={row['subject']}": 1.0,
        f"family={row['family']}": 1.0,
        f"benchmark={row['benchmark']}": 1.0,
        f"condition={row['condition']}": 1.0,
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
    for tok in toks[:30]:
        name = f"token={tok}"
        if name in vocab:
            feats[name] = 1.0
    return feats


def fm_score(feats: dict[str, float], bias: float, linear: dict[str, float], factors: dict[str, list[float]]) -> float:
    score = bias + sum(linear.get(name, 0.0) * value for name, value in feats.items())
    for k in range(FM_DIM):
        summed = 0.0
        squared = 0.0
        for name, value in feats.items():
            factor = factors.get(name)
            if factor is None:
                continue
            xv = factor[k] * value
            summed += xv
            squared += xv * xv
        score += 0.5 * (summed * summed - squared)
    return score


def fit_fm(train: list[dict[str, Any]]) -> tuple[float, dict[str, float], dict[str, list[float]], set[str]]:
    token_counts = Counter(tok for row in train for tok in row["tokens"])
    vocab = {f"token={tok}" for tok, _ in token_counts.most_common(1200)}
    rows = [(fm_features(row, vocab), row["y"]) for row in train]
    feature_names = sorted({name for feats, _ in rows for name in feats})
    rng = random.Random(4321)
    bias = logit(sum(row["y"] for row in train) / max(1, len(train)))
    linear = {name: 0.0 for name in feature_names}
    factors = {name: [rng.uniform(-0.01, 0.01) for _ in range(FM_DIM)] for name in feature_names}
    for epoch in range(FM_EPOCHS):
        rng.shuffle(rows)
        for feats, y in rows:
            pred = sigmoid(fm_score(feats, bias, linear, factors))
            grad = pred - y
            bias -= FM_LR * grad * 0.05
            for name, value in feats.items():
                linear[name] = linear[name] * (1.0 - FM_LR * L2) - FM_LR * grad * value
            sums = [0.0] * FM_DIM
            for name, value in feats.items():
                vec = factors[name]
                for k in range(FM_DIM):
                    sums[k] += vec[k] * value
            for name, value in feats.items():
                vec = factors[name]
                for k in range(FM_DIM):
                    grad_v = grad * value * (sums[k] - vec[k] * value)
                    vec[k] = vec[k] * (1.0 - FM_LR * L2) - FM_LR * grad_v
    return bias, linear, factors, vocab


def predict_fm(row: dict[str, Any], bias: float, linear: dict[str, float], factors: dict[str, list[float]], vocab: set[str]) -> float:
    return safe(sigmoid(fm_score(fm_features(row, vocab), bias, linear, factors)))


def demand_vector(item: str) -> dict[str, float]:
    toks = tokens(item)
    tokset = set(toks)
    text = normalize(item)
    word_count = len(toks)
    number_count = sum(tok.isdigit() for tok in toks)
    option_markers = sum(1 for marker in (" a ", " b ", " c ", " d ", "(a)", "(b)", "(c)", "(d)") if marker in f" {text} ")
    demand = {skill: 0.15 for skill in DEMAND_SKILLS}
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


def fit_demand_model(train: list[dict[str, Any]], art: dict[str, Any]):
    global_mean = art["global_mean"]
    global_logit = logit(global_mean)
    subject_skill: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    family_skill: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    demand_rows = []
    for row in train:
        d = demand_vector(row["item_text"])
        demand_rows.append((row, d))
        for skill, value in d.items():
            if value >= 0.45:
                subject_skill[row["subject"]][skill][0] += row["y"]
                subject_skill[row["subject"]][skill][1] += 1
                family_skill[row["family"]][skill][0] += row["y"]
                family_skill[row["family"]][skill][1] += 1
    subject_profiles = {
        subject: {
            skill: (vals.get(skill, [0.0, 0])[0] + global_mean * 35.0) / (vals.get(skill, [0.0, 0])[1] + 35.0)
            for skill in DEMAND_SKILLS
        }
        for subject, vals in subject_skill.items()
    }
    family_profiles = {
        family: {
            skill: (vals.get(skill, [0.0, 0])[0] + global_mean * 60.0) / (vals.get(skill, [0.0, 0])[1] + 60.0)
            for skill in DEMAND_SKILLS
        }
        for family, vals in family_skill.items()
    }

    def profile(row: dict[str, Any]) -> dict[str, float]:
        sp = subject_profiles.get(row["subject"], {})
        fp = family_profiles.get(row["family"], {})
        return {skill: 0.75 * sp.get(skill, global_mean) + 0.25 * fp.get(skill, global_mean) for skill in DEMAND_SKILLS}

    def feats(row: dict[str, Any]) -> dict[str, float]:
        demand = demand_vector(row["item_text"])
        ability = profile(row)
        gaps = {skill: ability[skill] - demand[skill] for skill in DEMAND_SKILLS}
        prior = raw_features(row, art)["prior_logit"]
        out = {
            "prior_logit": prior,
            "weighted_gap": sum(demand[s] * gaps[s] for s in DEMAND_SKILLS) / max(0.1, sum(demand.values())),
            "dot": sum(demand[s] * ability[s] for s in DEMAND_SKILLS) / max(0.1, sum(demand.values())),
            "min_gap": min(gaps.values()),
            "exceeded": sum(1.0 for s in DEMAND_SKILLS if demand[s] > ability[s] + 0.05) / len(DEMAND_SKILLS),
            "demand_total": sum(demand.values()) / len(DEMAND_SKILLS),
        }
        for skill in DEMAND_SKILLS:
            out[f"demand_{skill}"] = demand[skill]
            out[f"ability_{skill}"] = ability[skill]
            out[f"gap_{skill}"] = gaps[skill]
        return out

    rows = [(feats(row), row["y"]) for row in train]
    names = sorted(rows[0][0])
    bias = global_logit
    weights = {name: 0.0 for name in names}
    rng = random.Random(987)
    for epoch in range(DEMAND_EPOCHS):
        rng.shuffle(rows)
        for f, y in rows:
            score = bias + sum(weights[name] * f[name] for name in names)
            pred = sigmoid(score)
            grad = pred - y
            bias -= DEMAND_LR * grad * 0.05
            for name in names:
                weights[name] = weights[name] * (1.0 - DEMAND_LR * L2) - DEMAND_LR * grad * f[name]
    return bias, weights, feats


def predict_demand(row: dict[str, Any], bias: float, weights: dict[str, float], feat_fn) -> float:
    f = feat_fn(row)
    score = bias + sum(weights.get(name, 0.0) * value for name, value in f.items())
    return safe(0.55 * sigmoid(f["prior_logit"]) + 0.45 * sigmoid(score))


def fit_logistic(train: list[dict[str, Any]], art: dict[str, Any]) -> tuple[float, dict[str, float], dict[str, dict[str, float]]]:
    rows = [(raw_features(row, art), row["y"]) for row in train]
    names = sorted(rows[0][0])
    stats = {}
    for name in names:
        vals = [r[name] for r, _ in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        stats[name] = {"mean": mean, "std": math.sqrt(var) or 1.0}
    zrows = [({name: (r[name] - stats[name]["mean"]) / stats[name]["std"] for name in names}, y) for r, y in rows]
    bias = logit(art["global_mean"])
    weights = {name: 0.0 for name in names}
    rng = random.Random(321)
    for epoch in range(EPOCHS):
        rng.shuffle(zrows)
        for r, y in zrows:
            score = bias + sum(weights[name] * r[name] for name in names)
            pred = sigmoid(score)
            grad = pred - y
            bias -= LR * grad * 0.05
            for name in names:
                weights[name] = weights[name] * (1.0 - LR * L2) - LR * grad * r[name]
    return bias, weights, stats


def predict_tabular(row: dict[str, Any], art: dict[str, Any], bias: float, weights: dict[str, float], stats: dict[str, dict[str, float]], blend: float) -> float:
    feats = raw_features(row, art)
    prior = sigmoid(feats["prior_logit"])
    if not weights:
        return safe(prior)
    score = bias
    for name, value in feats.items():
        stat = stats[name]
        score += weights[name] * ((value - stat["mean"]) / stat["std"])
    return safe((1.0 - blend) * prior + blend * sigmoid(score))


def main() -> None:
    rows = load_rows()
    train = [row for row in rows if not is_validation_item(row["item_id"])]
    val = [row for row in rows if is_validation_item(row["item_id"])]
    art = build_artifacts(train)
    bias, weights, stats = fit_logistic(train, art)
    fm_bias, fm_linear, fm_factors, fm_vocab = fit_fm(train)
    demand_bias, demand_weights, demand_feat_fn = fit_demand_model(train, art)
    results = {
        "rows": len(rows),
        "train_rows": len(train),
        "val_rows": len(val),
        "global_mean_train": art["global_mean"],
        "metrics": {},
    }
    for name, pred_fn in {
        "constant_0_62": lambda row: 0.62,
        "train_global_mean": lambda row: art["global_mean"],
        "prior_tables": lambda row: safe(sigmoid(raw_features(row, art)["prior_logit"])),
        "tabular_blend_0_15": lambda row: predict_tabular(row, art, bias, weights, stats, 0.15),
        "tabular_blend_0_35": lambda row: predict_tabular(row, art, bias, weights, stats, 0.35),
        "tabular_blend_0_60": lambda row: predict_tabular(row, art, bias, weights, stats, 0.60),
        "factorization_machine": lambda row: predict_fm(row, fm_bias, fm_linear, fm_factors, fm_vocab),
        "ability_demand": lambda row: predict_demand(row, demand_bias, demand_weights, demand_feat_fn),
    }.items():
        pairs = [(row["y"], pred_fn(row)) for row in val]
        results["metrics"][name] = {
            "negative_log_loss": neg_log_loss(pairs),
            "mean_prediction": sum(p for _, p in pairs) / max(1, len(pairs)),
        }
    OUT.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
