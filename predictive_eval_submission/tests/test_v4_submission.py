from __future__ import annotations

import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"


def load_module(path: Path, name: str):
    previous_path = list(sys.path)
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = previous_path


def sample_input() -> dict[str, str]:
    return {
        "benchmark": "mmlu",
        "condition": "zero-shot",
        "subject_content": "Name: sample model\nOrganization: sample org",
        "item_content": "Which planet is known as the red planet",
    }


def assert_probability(value: float) -> None:
    assert isinstance(value, float)
    assert math.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_predict_contract_on_current_submission() -> None:
    model = load_module(SUBMISSION / "model.py", "current_submission_model")
    value = model.predict(sample_input(), labeled=[])
    assert_probability(value)


def test_acquisition_contract_on_current_submission() -> None:
    labeling = load_module(SUBMISSION / "labeling.py", "current_submission_labeling")
    value = labeling.acquisition_function(sample_input())
    assert isinstance(value, float)
    assert math.isfinite(value)


def test_v9_artifact_changes_prediction(tmp_path: Path) -> None:
    work = tmp_path / "submission"
    work.mkdir()
    shutil.copy(SUBMISSION / "model.py", work / "model.py")
    artifact = {
        "global_mean": 0.5,
        "bias": 0.0,
        "weights": {
            "prior_logit": 1.0,
            "type_math": 0.5,
        },
        "stats": {
            "prior_logit": {"mean": 0.0, "std": 1.0},
            "type_math": {"mean": 0.0, "std": 1.0},
        },
        "tables": {
            "subject": {
                "name: sample model organization: sample org": {"mean": 0.8, "count": 100},
            },
            "benchmark": {},
            "condition": {},
            "subject_benchmark": {},
            "benchmark_condition": {},
        },
        "tokens": {},
    }
    (work / "v9_artifacts.json").write_text(json.dumps(artifact), encoding="utf-8")
    model = load_module(work / "model.py", "temp_v9_model")
    ex = sample_input()
    ex["item_content"] = "solve this equation for the variable"
    value = model.predict(ex, labeled=[])
    assert_probability(value)
    assert value > 0.5


def test_adaptive_labels_can_shift_prediction_down() -> None:
    model = load_module(SUBMISSION / "model.py", "adaptive_submission_model")
    ex = sample_input()
    base = model.predict(ex, labeled=[])
    labeled = [
        {**ex, "label": 0},
        {**ex, "item_content": "another item", "label": 0},
        {**ex, "item_content": "third item", "label": 0},
    ]
    adapted = model.predict(ex, labeled=labeled)
    assert_probability(base)
    assert_probability(adapted)
    assert adapted <= base


def test_submission_headers_are_lowercase_and_plain() -> None:
    punctuation = set(".,:;!?/()[]{}")
    for path in [SUBMISSION / "model.py", SUBMISSION / "labeling.py"]:
        text = path.read_text(encoding="utf-8")
        assert text.startswith('"""')
        header = text.split('"""', 2)[1]
        letters = [ch for ch in header if ch.isalpha()]
        assert "".join(letters) == "".join(letters).lower()
        assert not any(ch in punctuation for ch in header)
