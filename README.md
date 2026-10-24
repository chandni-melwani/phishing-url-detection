# Phishing URL Detection — Research Dashboard

**Cross-Source and Temporal Generalization of Lightweight Machine Learning for Phishing URL Detection**

---

## Overview

This project evaluates whether a lightweight, URL-only phishing detector that performs
well on a conventional split still generalizes to later URLs (temporal shift) and to
URLs from a different source (source shift).

No network calls are made during feature extraction, model inference, or the dashboard.
All features are computed deterministically from the URL string alone.

---

## Datasets

| Source | ID | License | Fields used |
|---|---|---|---|
| PhreshPhish | `phreshphish/phreshphish` on Hugging Face, commit `TBD` | CC BY 4.0 | url, label, date |
| PhiUSIIL | UCI dataset id 967, version `TBD` | CC BY 4.0 | URL, label (flipped: 1=phishing) |

Pinned dataset versions are recorded in [`config/data.yaml`](config/data.yaml)
after the Stage 1 audit.

---

## Feature Definitions

See [`docs/feature_definitions.md`](docs/feature_definitions.md) (populated in Stage 3).

---

## Evaluation Protocol

Three experiments:

| Exp | Data | Split strategy |
|---|---|---|
| E1 | PhreshPhish | Domain-grouped, stratified, ~70/15/15 |
| E2 | PhreshPhish | Chronological at approved month boundaries |
| E3a | PhreshPhish → PhiUSIIL | Train on E2 train, test on all of PhiUSIIL |
| E3b | PhiUSIIL → PhreshPhish | Train on PhiUSIIL, test on E2 test period |

Full protocol documented in [`docs/protocol.md`](docs/protocol.md) (populated in Stage 2).

---

## Reproducing Results

```powershell
# Install dependencies (Python 3.12, 64-bit)
pip install -r requirements.txt

# Stage 1: Data audit
powershell -ExecutionPolicy Bypass -File scripts\run_stage1.ps1

# Stage 2: Preprocessing and splits
powershell -ExecutionPolicy Bypass -File scripts\run_stage2.ps1

# Stage 3: Feature extraction
powershell -ExecutionPolicy Bypass -File scripts\run_stage3.ps1

# Stage 4: Train models (E1 baselines)
powershell -ExecutionPolicy Bypass -File scripts\run_stage4.ps1

# Stage 5: E2 and E3 evaluation
powershell -ExecutionPolicy Bypass -File scripts\run_stage5.ps1

# Stage 6: Analysis
powershell -ExecutionPolicy Bypass -File scripts\run_stage6.ps1

# Stage 7: Explanations
powershell -ExecutionPolicy Bypass -File scripts\run_stage7.ps1

# Stage 8: Launch dashboard
powershell -ExecutionPolicy Bypass -File scripts\run_stage8.ps1
```

---

## Limitations

- Cross-source and temporal evaluation is an active research area; this project is a
  careful, reproducible evaluation, not a new method.
- Source and time are partly confounded in cross-source transfer (A↔B).
- Public datasets reflect their collection process; results may not match live traffic.
- URL-only features cannot detect all phishing; the tool is a risk indicator only.

---

## License

Code: MIT. Datasets: CC BY 4.0 (see dataset citations above).
