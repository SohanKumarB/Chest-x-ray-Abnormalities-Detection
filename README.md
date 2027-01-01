# Chest X-ray Abnormality Detection

A Streamlit research prototype that screens chest radiographs in three stages:

1. **Domain gate** — rejects anything that is not a frontal chest radiograph
   (photos, documents, charts, noise, CT slices) before classification runs.
   Uses the published Hugging Face DenseNet121 + Isolation-Forest OOD gate when
   reachable, and a built-in offline radiograph screen otherwise.
2. **Classification** — EfficientNet-B0 with a 3-class head:
   `Normal` / `Pneumonia` / `Tuberculosis`, plus a reliability guard that
   reports *inconclusive* instead of a class when the answer is not trustworthy.
3. **Localisation** — Grad-CAM heatmap over the predicted class, with a PDF and
   TXT report per scan and a searchable history.

> **Not a medical device.** Educational research prototype; not clinically
> validated and not a substitute for a radiologist.

> **Read this before quoting the model's accuracy:**
> [`MODEL_DIAGNOSIS.md`](MODEL_DIAGNOSIS.md). The checkpoint that ships in
> `models/efficientnet_b0_best.pth` learned dataset artefacts (bright margins,
> acquisition style) rather than lung pathology, and the numbers in the original
> `evaluation_results.txt` were not reproducible. The report explains the
> evidence and the retraining pipeline that fixes it.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open <http://localhost:8501>, go to **X-ray Analysis**, and upload a chest
X-ray. The checkpoint at `models/efficientnet_b0_best.pth` (16 MB) is required
and is already in the repository.

Environment variables worth knowing (on Streamlit Community Cloud, where there
is no env-var UI, put the same keys in a `[pulmoai]` secrets table — see
[`DEPLOYMENT.md`](DEPLOYMENT.md)):

| variable | default | effect |
|---|---|---|
| `PULMOAI_GATE_BACKEND` | `auto` | `auto`, `hf` (require Hugging Face), `local` (offline screen only) |
| `PULMOAI_GATE_CACHE` | `~/.cache/pulmoai_domain_gate` | where Hugging Face gate files are cached |
| `PULMOAI_CONFIDENCE_FLOOR` | `0.60` | below this top probability the result is labelled inconclusive |
| `PULMOAI_ENTROPY_CEILING` | `0.85` | above this normalised entropy the result is labelled inconclusive |

## Deploy

See [`DEPLOYMENT.md`](DEPLOYMENT.md) for step-by-step instructions for
Streamlit Community Cloud, Hugging Face Spaces, Render, and a plain VM/Docker
host, including resource sizing, health checks and the persistence caveat.

TL;DR with Docker:

```bash
docker build -t cxr-app .
docker run -p 8501:8501 -e PORT=8501 cxr-app
```

## Train, evaluate and audit

```bash
python train_model.py --data chest_xray_dataset          # leakage-safe fine-tuning
python evaluate_model.py --data chest_xray_dataset/test  # honest metrics + probes
python diagnose_model.py --images path/to/xrays          # is the model looking at anatomy?
```

`train_model.py` merges exact and near duplicates into groups and splits by
group, fine-tunes the last blocks of the backbone, and adds random margin
augmentation. It writes `models/training_history.json` and
`models/split_manifest.json`; `evaluate_model.py` then computes every number
from those artefacts and writes `evaluation/` (TXT, JSON and four PNGs).

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

32 tests cover the domain gate decision rules, the reliability guard, and the
training pipeline (duplicate grouping, split isolation, metrics).

## Layout

| file | role |
|---|---|
| `app.py` | the Streamlit UI: gate, prediction, Grad-CAM, reports, history |
| `chest_xray_validator.py` | Stage 1 domain gate (Hugging Face + offline backends) |
| `reliability.py` | Stage 2 inconclusive-result guard |
| `train_model.py` | leakage-safe training and fine-tuning |
| `evaluate_model.py` | evaluation with leakage and robustness checks |
| `diagnose_model.py` | audit that answers "is it looking at anatomy?" |
| `MODEL_DIAGNOSIS.md` | root-cause analysis of the always-Tuberculosis failure |
| `DEPLOYMENT.md` | deployment runbook |
| `models/efficientnet_b0_best.pth` | the classifier checkpoint the app loads |

## Data

No images are redistributed here. Training expects
`chest_xray_dataset/<class>/...` or `chest_xray_dataset/<split>/<class>/...`
with `Normal`, `Pneumonia` and `Tuberculosis` folders.
