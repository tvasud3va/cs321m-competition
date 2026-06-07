"""run local ablations for the predictive evaluation challenge"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Callable

import local_item_validation as liv


OUT = Path(__file__).parent / "ablation_results.json"
ABLATION_EPOCHS = 3
ABLATION_LR = 0.025
ABLATION_L2 = 5e-4


FeatureTransform = Callable[[dict[str, float]], dict[str, float]]


def row_split(row: dict, fraction: float = liv.VAL_FRACTION) -> bool:
    text = f"{row['item_id']}||{row['subject']}||{row['benchmark']}||{row['condition']}"
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest()
    return int(digest, 16) / float(16**8) < fraction


def identity(feats: dict[str, float]) -> dict[str, float]:
    return dict(feats)


def without_subject(feats: dict[str, float]) -> dict[str, float]:
    out = dict(feats)
    for name in ("subject_delta", "subject_benchmark_delta", "params", "release_year"):
        out[name] = 0.0
    return out


def without_benchmark_condition(feats: dict[str, float]) -> dict[str, float]:
    out = dict(feats)
    for name in ("benchmark_delta", "condition_delta", "subject_benchmark_delta", "benchmark_condition_delta"):
        out[name] = 0.0
    return out


def without_item_text(feats: dict[str, float]) -> dict[str, float]:
    out = dict(feats)
    for name in list(out):
        if name.startswith("knn_") or name.startswith("type_"):
            out[name] = 0.0
    for name in ("log_length", "short_item", "long_item", "has_numbers", "number_count"):
        out[name] = 0.0
    return out


def table_delta_no_smoothing(table: dict[str, dict[str, float | int]], key: str, global_logit: float) -> float:
    row = table.get(key)
    if not row:
        return 0.0
    return liv.logit(float(row["mean"])) - global_logit


def raw_features_no_smoothing(row: dict, art: dict) -> dict[str, float]:
    feats = liv.raw_features(row, art)
    global_logit = liv.logit(art["global_mean"])
    tables = art["tables"]
    subject = row["subject"]
    benchmark = row["benchmark"]
    condition = row["condition"]
    feats["subject_delta"] = table_delta_no_smoothing(tables["subject"], subject, global_logit)
    feats["benchmark_delta"] = table_delta_no_smoothing(tables["benchmark"], benchmark, global_logit)
    feats["condition_delta"] = table_delta_no_smoothing(tables["condition"], condition, global_logit)
    feats["subject_benchmark_delta"] = table_delta_no_smoothing(tables["subject_benchmark"], f"{subject} || {benchmark}", global_logit)
    feats["benchmark_condition_delta"] = table_delta_no_smoothing(tables["benchmark_condition"], f"{benchmark} || {condition}", global_logit)
    score = global_logit
    score += 0.7 * feats["subject_delta"]
    score += 0.5 * feats["benchmark_delta"]
    score += 0.4 * feats["condition_delta"]
    score += 0.5 * feats["subject_benchmark_delta"]
    score += 0.4 * feats["benchmark_condition_delta"]
    feats["prior_logit"] = liv.logit(liv.sigmoid(score))
    return feats


def build_feature_rows(train: list[dict], art: dict, transform: FeatureTransform, no_smoothing: bool) -> tuple[list[tuple[dict[str, float], float]], list[str]]:
    rows = []
    for row in train:
        feats = raw_features_no_smoothing(row, art) if no_smoothing else liv.raw_features(row, art)
        rows.append((transform(feats), row["y"]))
    names = sorted(rows[0][0])
    return rows, names


def fit_logistic_variant(train: list[dict], art: dict, transform: FeatureTransform = identity, no_smoothing: bool = False):
    rows, names = build_feature_rows(train, art, transform, no_smoothing)
    stats = {}
    for name in names:
        vals = [r[name] for r, _ in rows]
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        stats[name] = {"mean": mean, "std": math.sqrt(var) or 1.0}
    zrows = [({name: (r[name] - stats[name]["mean"]) / stats[name]["std"] for name in names}, y) for r, y in rows]
    bias = liv.logit(art["global_mean"])
    weights = {name: 0.0 for name in names}
    rng = random.Random(321)
    for _ in range(ABLATION_EPOCHS):
        rng.shuffle(zrows)
        for feats, y in zrows:
            score = bias + sum(weights[name] * feats[name] for name in names)
            pred = liv.sigmoid(score)
            grad = pred - y
            bias -= ABLATION_LR * grad * 0.05
            for name in names:
                weights[name] = weights[name] * (1.0 - ABLATION_LR * ABLATION_L2) - ABLATION_LR * grad * feats[name]
    return bias, weights, stats, transform, no_smoothing


def predict_variant(row: dict, art: dict, model, blend: float = 0.60, calibrated: bool = True) -> float:
    bias, weights, stats, transform, no_smoothing = model
    feats = raw_features_no_smoothing(row, art) if no_smoothing else liv.raw_features(row, art)
    feats = transform(feats)
    prior = liv.sigmoid(feats["prior_logit"])
    score = bias
    for name, value in feats.items():
        stat = stats[name]
        score += weights[name] * ((value - stat["mean"]) / stat["std"])
    model_p = liv.sigmoid(score)
    if calibrated:
        return liv.safe((1.0 - blend) * prior + blend * model_p)
    return liv.clip(model_p)


def adaptive_prediction(row: dict, base_p: float, labeled_by_benchmark: dict[str, list[float]]) -> float:
    ys = labeled_by_benchmark.get(row["benchmark"], [])
    if len(ys) < 2:
        return base_p
    adaptive = (sum(ys) + 2.0) / (len(ys) + 4.0)
    return liv.clip(0.75 * base_p + 0.25 * adaptive)


def metrics_for(val: list[dict], pred_fn: Callable[[dict], float]) -> dict[str, float]:
    pairs = [(row["y"], pred_fn(row)) for row in val]
    return {
        "negative_log_loss": liv.neg_log_loss(pairs),
        "mean_prediction": sum(p for _, p in pairs) / max(1, len(pairs)),
    }


def run_split(rows: list[dict], split_name: str, is_val_fn: Callable[[dict], bool]) -> dict:
    train = [row for row in rows if not is_val_fn(row)]
    val = [row for row in rows if is_val_fn(row)]
    art = liv.build_artifacts(train)
    full = fit_logistic_variant(train, art)
    variants = {
        "full_model": full,
        "remove_subject_mean": fit_logistic_variant(train, art, without_subject),
        "remove_benchmark_condition": fit_logistic_variant(train, art, without_benchmark_condition),
        "remove_item_text": fit_logistic_variant(train, art, without_item_text),
        "remove_smoothing": fit_logistic_variant(train, art, identity, True),
    }
    labeled_by_benchmark: dict[str, list[float]] = {}
    for row in val:
        labeled_by_benchmark.setdefault(row["benchmark"], [])
        if len(labeled_by_benchmark[row["benchmark"]]) < 5:
            labeled_by_benchmark[row["benchmark"]].append(1.0 if row["y"] >= 0.5 else 0.0)
    metrics = {}
    for name, model in variants.items():
        metrics[name] = metrics_for(val, lambda row, m=model: predict_variant(row, art, m))
    metrics["remove_calibration"] = metrics_for(val, lambda row: predict_variant(row, art, full, calibrated=False))
    metrics["with_adaptive_labels"] = metrics_for(
        val,
        lambda row: adaptive_prediction(row, predict_variant(row, art, full), labeled_by_benchmark),
    )
    return {
        "split": split_name,
        "train_rows": len(train),
        "val_rows": len(val),
        "global_mean_train": art["global_mean"],
        "metrics": metrics,
    }


def main() -> None:
    rows = liv.load_rows()
    item_split = run_split(rows, "item_held_out", lambda row: liv.is_validation_item(row["item_id"]))
    random_split = run_split(rows, "random_row", row_split)
    results = {
        "rows": len(rows),
        "splits": {
            "item_held_out": item_split,
            "random_row": random_split,
        },
    }
    OUT.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
