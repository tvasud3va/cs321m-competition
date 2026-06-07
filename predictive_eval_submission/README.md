# Predictive Evaluation Challenge Submission

This folder is a Codabench-ready baseline for the Predictive Evaluation
Competition at https://www.codabench.org/competitions/15934/.

## Files

- `submission/model.py`: required Codabench entry point.
- `submission/labeling.py`: optional active-labeling entry point.
- `train_lookup_baseline.py`: offline helper that fits `baseline_artifacts.json`
  from `aims-foundations/measurement-db`.
- `smoke_test.py`: quick local import/signature test.

## Quick Check

```bash
python smoke_test.py
```

## Optional Offline Training

Install `datasets` in your local environment, then run:

```bash
python train_lookup_baseline.py
```

This creates `submission/baseline_artifacts.json`, which `model.py` loads at
module import time. The submitted code does not make network calls at runtime.

## Build ZIP

From this directory:

```bash
cd submission
zip -r ../submission.zip model.py labeling.py baseline_artifacts.json
```

If `baseline_artifacts.json` does not exist yet:

```bash
cd submission
zip -r ../submission.zip model.py labeling.py
```
