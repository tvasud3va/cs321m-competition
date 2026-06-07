from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).parent / "submission"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    model = load("submission_model", ROOT / "model.py")
    labeling = load("submission_labeling", ROOT / "labeling.py")

    ex = {
        "benchmark": "MMLU",
        "condition": "zero-shot",
        "subject_content": "ExampleAI, a frontier language model.",
        "item_content": "Which planet is known as the Red Planet?",
    }
    labeled = [
        {**ex, "label": 1},
        {**ex, "item_content": "A harder unrelated question.", "label": 0},
    ]

    p = model.predict(ex, labeled)
    a = labeling.acquisition_function(ex)
    assert isinstance(p, float), type(p)
    assert 0.0 <= p <= 1.0, p
    assert isinstance(a, float), type(a)
    assert a == a and a not in (float("inf"), float("-inf")), a
    print(f"predict={p:.4f} acquisition={a:.4f}")


if __name__ == "__main__":
    main()
