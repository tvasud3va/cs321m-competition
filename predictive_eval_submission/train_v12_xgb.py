"""train v12 xgboost tabular artifact"""

from __future__ import annotations

import json
from pathlib import Path

import xgboost as xgb

import local_item_validation as liv


OUT = Path(__file__).parent / "submission_v12_xgb_dir" / "v12_xgb_artifacts.json"


def main() -> None:
    rows = liv.load_rows()
    art = liv.build_artifacts(rows)
    feature_rows = [liv.raw_features(row, art) for row in rows]
    names = sorted(feature_rows[0])
    x = [[features[name] for name in names] for features in feature_rows]
    y = [row["y"] for row in rows]
    dtrain = xgb.DMatrix(x, label=y, feature_names=names)
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "lambda": 2.0,
        "alpha": 0.05,
        "tree_method": "hist",
        "seed": 321,
    }
    booster = xgb.train(params, dtrain, num_boost_round=120)
    artifact = {
        "version": "v12_xgb",
        "feature_names": names,
        "global_mean": art["global_mean"],
        "tables": art["tables"],
        "tokens": art["tokens"],
        "trees": [json.loads(tree) for tree in booster.get_dump(dump_format="json")],
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(artifact, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT} with {len(artifact['trees'])} trees and {len(names)} features")


if __name__ == "__main__":
    main()
