# Chest X-ray Abnormality Detection

An end-to-end research prototype that screens chest radiographs in three stages —
**domain gate → classification → visual localisation** — and refuses to pretend
when it is not sure.

**[🚀 Live demo](https://chest-x-ray-abnormalities-detection.streamlit.app/)** ·
[Deployment runbook](DEPLOYMENT.md) ·
[Model diagnosis report](MODEL_DIAGNOSIS.md)

> ⚠️ **Not a medical device.** Educational research prototype. It is not
> clinically validated, it does not confirm or exclude disease, and its output
> must never be used for treatment decisions. Always consult a qualified
> radiologist or physician.

> 📋 **Before quoting any accuracy number**, read
> [`MODEL_DIAGNOSIS.md`](MODEL_DIAGNOSIS.md). The checkpoint currently shipped in
> `models/` learned dataset artefacts (bright margins, acquisition style) rather
> than lung pathology, and the numbers originally published in
> `evaluation_results.txt` were not reproducible from the code. The report
> contains the evidence and the retraining pipeline that fixes it.

---

## Table of contents

1. [What it does](#what-it-does)
2. [Try the live demo](#try-the-live-demo)
3. [How the pipeline works](#how-the-pipeline-works)
4. [Features](#features)
5. [Accounts and scan history](#accounts-and-scan-history)
6. [Repository structure](#repository-structure)
7. [Quickstart](#quickstart)
8. [Configuration](#configuration)
9. [Deployment](#deployment)
10. [Training](#training)
11. [Evaluation and auditing](#evaluation-and-auditing)
12. [Model performance and known limitations](#model-performance-and-known-limitations)
13. [Dataset](#dataset)
14. [Tests](#tests)
15. [Tech stack](#tech-stack)
16. [Legacy scripts](#legacy-scripts)
17. [Disclaimer](#disclaimer)
18. [Acknowledgements](#acknowledgements)

---

## What it does

Upload a chest X-ray and the app:

1. **Checks that it is a chest X-ray at all.** A domain gate rejects phone
   photos, document scans, charts, screenshots, noise, blank images and CT
   slices *before* any diagnosis is attempted.
2. **Classifies it** with EfficientNet-B0 into `Normal`, `Pneumonia` or
   `Tuberculosis`, and applies a reliability guard: if the answer is not
   trustworthy, the app reports **"inconclusive"** instead of a confident label.
3. **Shows where it looked** with a Grad-CAM heatmap over the predicted class,
   and produces a downloadable PDF/TXT report.
4. **Keeps a searchable history** of scans analysed in the session (and in the
   SQLite store, where the host allows a writable disk).

Each stage is independently inspectable: the UI names the active gate backend,
prints the full probability distribution, echoes the reliability thresholds in
force, and reports the exact rejection reason when the gate blocks an upload.

---

## Try the live demo

**<https://chest-x-ray-abnormalities-detection.streamlit.app/>**

1. Open the URL → **X-ray Analysis**.
2. Upload a chest X-ray (any public dataset sample works).
3. Expect: a green *Valid chest X-ray* badge, the predicted class or an
   *inconclusive* verdict, the probability bars, and the Grad-CAM overlay.
4. Upload a photo of a dog, a screenshot of a spreadsheet, or a blank PNG — the
   gate should reject them with a specific reason.

Notes about the free hosting tier: the app **sleeps after ~12 hours without
traffic** (the next visitor clicks *"Yes, get this app back up!"* and waits ~30 s),
it runs on shared CPU, and the filesystem is **ephemeral** — scan history resets
on every restart. It is a public app: anyone with the link can upload images.

---

## How the pipeline works

```
             upload
                │
                ▼
   ┌────────────────────────────┐
   │ STAGE 1 · Domain gate      │  not a chest X-ray? ──► rejected, no prediction
   │  Hugging Face DenseNet121  │
   │  + Isolation-Forest OOD    │
   │  (or built-in offline      │
   │   radiograph screen)       │
   └────────────┬───────────────┘
                ▼
   ┌────────────────────────────┐
   │ STAGE 2 · Classification   │  EfficientNet-B0, 3 classes, 224×224
   │  Normal / Pneumonia / TB   │
   └────────────┬───────────────┘
                ▼
   ┌────────────────────────────┐
   │ STAGE 2b · Reliability     │  top prob < 0.60  or  normalised
   │  guard                     │  entropy > 0.85 ──► "inconclusive"
   └────────────┬───────────────┘
                ▼
   ┌────────────────────────────┐
   │ STAGE 3 · Grad-CAM         │  heatmap for the predicted class
   │ + PDF / TXT report         │  + persisted history entry
   └────────────────────────────┘
```

### Stage 1 — domain gate (`chest_xray_validator.py`)

Two interchangeable backends behind one interface:

| backend | what it is | when it is used |
|---|---|---|
| **Hugging Face** | the official [`FarhanKO/lung-disease-prediction`](https://huggingface.co/FarhanKO/lung-disease-prediction) pipeline: DenseNet121 embeddings + an Isolation-Forest OOD gate, ~40 MB, cached after the first download | when `huggingface_hub` is installed **and** `huggingface.co` is reachable |
| **Built-in screen** | dependency-free image statistics: colour (chroma/saturation), dynamic range, large-scale structure, edge energy, noise autocorrelation, background darkness, aspect ratio | whenever the Hub backend is unavailable — so Stage 1 is *never* dead |

Thresholds were calibrated on confirmed radiographs (PA, lateral, portable ICU,
tinted film scans) and on negatives (colour photo, text document, chart,
gradient, noise, blank canvas, CT slice). The gate is selected with
`PULMOAI_GATE_BACKEND=auto|hf|local` and reports which backend is active in the
UI. A 4-second reachability probe avoids a stalled upload when the network is
blocked.

### Stage 2 — classifier

* **Backbone:** EfficientNet-B0 (ImageNet weights), 3-class linear head.
* **Input:** RGB, bilinear resize to **224×224** (aspect ratio not preserved),
  scaled to `[0,1]`, ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`.
* **Checkpoint:** `models/efficientnet_b0_best.pth` holds `model_state_dict`,
  `class_names`, the normalisation constants and training metadata. The app
  validates the architecture, the class count and the head shape before use.
* **Output:** softmax over `Normal`, `Pneumonia`, `Tuberculosis`.

### Stage 2b — reliability guard (`reliability.py`)

Because a softmax score is **not** a calibrated probability of disease, the app
only presents a class when it can justify it:

| condition | result |
|---|---|
| top probability ≥ `PULMOAI_CONFIDENCE_FLOOR` (0.60) **and** normalised entropy ≤ `PULMOAI_ENTROPY_CEILING` (0.85) | class shown normally, with an "uncalibrated" note |
| top probability below the floor | **inconclusive**, best guess labelled as such |
| normalised entropy above the ceiling | **inconclusive**, distribution reported as flat |

When inconclusive, the app withholds the category guidance, marks the history
entry `"<class> (inconclusive)"` and writes `RELIABILITY CHECK FAILED …` into the
PDF and TXT reports. Both thresholds are configurable.

### Stage 3 — localisation and reports

Grad-CAM hooks the last convolutional block, weights the feature maps by the
gradient of the predicted class, and overlays the normalised heatmap on the
original image (opacity adjustable in the UI). The PDF report (ReportLab) and the
TXT report contain the scan metadata, the probability table, the reliability
verdict, the overlay and the medical disclaimer.

---

## Features

- Three-stage screening with an explicit *"this is not a chest X-ray"* verdict.
- Honest uncertainty: **inconclusive** instead of confident nonsense.
- Grad-CAM explainability with adjustable overlay opacity.
- Optional accounts: guests keep a session-only history, signed-in users get a
  private, persistent scan history and report library — see
  [Accounts and scan history](#accounts-and-scan-history).
- PDF and TXT reports per scan, plus a searchable history with CSV export.
- Preprocessing inspector: original vs 224×224, tensor shape/dtype, normalised
  range, colourfulness warning.
- Retraining, evaluation and auditing tooling that is **leakage-aware**.
- 61 automated tests covering the gate rules, the reliability guard, the training
  pipeline, per-user history isolation and the deployment configuration.
- One-command deployment: Streamlit Community Cloud, Docker, Render blueprint.

---

## Accounts and scan history

The app is usable without an account. Signing in only changes where your history
lives — it is never a gate in front of the analysis.

| | guest (no account) | signed in |
|---|---|---|
| Run an analysis | yes | yes |
| Scan history | current browser session only, **cleared on refresh** | stored in SQLite, keyed to your account |
| PDF reports | download straight after the analysis | also listed under **Reports** on later visits |
| Visible to other visitors | nothing | nothing — no visitor can read another visitor's scans or reports |

How it works:

- **Sign-up is optional and local.** The sidebar carries *Sign in* / *Create
  account* tabs. Users live in a small SQLite database
  (`pulmoai_history.sqlite3` next to `app.py`, overridable with
  `PULMOAI_HISTORY_DB`). Passwords are stored as PBKDF2-SHA256 hashes (200 000
  iterations, per-user random salt) — never in clear text, never logged.
  Usernames are 3–32 characters, passwords at least 8.
- **Owner-scoped storage** (`accounts.py`). Every saved scan carries a `user_key`:
  `local:<username>` for a local account, `oidc:<email>` when Streamlit's
  built-in OIDC is configured. Every load, delete and clear filters on that key,
  so clearing your history cannot touch anyone else's. Rows written before this
  change have no owner and stay invisible to everybody.
- **Guests never touch the database.** With no account the app keeps history in
  Streamlit's per-session state (`st.session_state.history`), so a refresh, a new
  tab or a different browser starts empty. The history page says so explicitly
  and the clear button is labelled *Clear session history*.
- **Sign-in / sign-out swap the view.** The app compares the current identity
  with the owner of the loaded history and reloads on change, so signing out
  immediately drops the previous account's scans and any on-screen result.
- **Ephemeral by design.** On Streamlit Community Cloud the SQLite file lives on
  the ephemeral disk: a reboot, redeploy or a long sleep can reset it, which
  signs everyone out and empties stored history. That is an accepted trade-off
  for a public demo — no external database is involved.
- Streamlit's built-in **SSO/OIDC** works too: add an `[auth]` block to secrets
  and the sidebar shows *Sign in with SSO*, using the verified email as the
  storage key. Local accounts and SSO can be used side by side.
- Account deletion is not exposed in the demo UI; remove the row from `users`
  (plus its rows in `analyses`) or let the ephemeral disk reset it.

---

## Repository structure

```
.
├── app.py                      # Streamlit UI: gate → prediction → Grad-CAM → reports → history
├── chest_xray_validator.py     # Stage 1 domain gate (Hugging Face + offline backends)
├── reliability.py              # Stage 2b inconclusive-result guard (thresholds live here)
├── accounts.py                 # optional accounts + owner-scoped scan storage (SQLite)
├── train_model.py              # leakage-safe fine-tuning (duplicate-grouped splits)
├── evaluate_model.py           # honest metrics + robustness + leakage checks
├── diagnose_model.py           # audit: "is the model looking at anatomy?"
├── models/
│   ├── efficientnet_b0_best.pth    # the checkpoint the app loads (16 MB)
│   ├── best_tb_model.keras         # legacy Keras TB model — unused by the app
│   └── final_tb_model.keras        # legacy Keras TB model — unused by the app
├── tests/
│   ├── test_domain_gate.py         # gate decision rules
│   ├── test_reliability.py         # inconclusive guard
│   ├── test_training_pipeline.py   # duplicate grouping, split isolation, metrics
│   ├── test_accounts.py            # hashing, isolation, owner-scoped clear/delete
│   ├── test_history_isolation.py   # end-to-end: guests read nothing, users see only their own
│   └── test_deployment_config.py   # deploy configs stay consistent
├── .streamlit/config.toml      # upload limit, headless, usage stats off
├── requirements.txt            # production (CPU-only torch index)
├── requirements-dev.txt        # pytest + legacy opencv
├── Dockerfile · .dockerignore · render.yaml · runtime.txt
├── README.md · DEPLOYMENT.md · MODEL_DIAGNOSIS.md
└── (legacy helper scripts — see below)
```

---

## Quickstart

Requires Python **3.11+** (3.11 and 3.12 are the safe choices; torch wheels lag
the newest release).

```bash
git clone https://github.com/SohanKumarB/Chest-x-ray-Abnormalities-Detection.git
cd Chest-X-ray-Abnormalities-Detection

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # add -r requirements-dev.txt to run tests

streamlit run app.py
```

Open <http://localhost:8501>. The 16 MB checkpoint is already in the repository —
no download or API key is needed. First run on CPU takes a few seconds to load
the model; inference is ~0.1–0.5 s per image including Grad-CAM.

Docker alternative:

```bash
docker build -t cxr-app .
docker run -p 8501:8501 -e PORT=8501 cxr-app
```

---

## Configuration

Every setting is an environment variable, and on Streamlit Community Cloud —
where there is no environment-variable UI — the same keys can be supplied in a
`[pulmoai]` secrets table (the app maps them to `PULMOAI_*` before importing the
gate and the guard):

```toml
# .streamlit/secrets.toml  (or Advanced settings → Secrets on Cloud)
[pulmoai]
gate_backend = "local"
confidence_floor = "0.60"
entropy_ceiling = "0.85"
```

| variable | default | effect |
|---|---|---|
| `PULMOAI_GATE_BACKEND` | `auto` | `auto` (Hub first, then offline screen), `hf` (require the Hub), `local` (offline screen only) |
| `PULMOAI_GATE_CACHE` | `~/.cache/pulmoai_domain_gate` | where the Hub gate files are cached |
| `PULMOAI_GATE_PROBE_TIMEOUT` | `4` | seconds allowed for the Hub reachability probe |
| `PULMOAI_GATE_REVISION` | `main` | pin a Hugging Face revision/commit for the gate files |
| `PULMOAI_CONFIDENCE_FLOOR` | `0.60` | below this top probability the result is "inconclusive" |
| `PULMOAI_ENTROPY_CEILING` | `0.85` | above this normalised entropy the result is "inconclusive" |
| `PULMOAI_HISTORY_DB` | `pulmoai_history.sqlite3` | SQLite file holding accounts and owner-scoped scan history |

---

## Deployment

Full runbook: **[DEPLOYMENT.md](DEPLOYMENT.md)**. Summary:

| host | how | notes |
|---|---|---|
| **Streamlit Community Cloud** (current) | repo → *Create app* → `app.py`; pick **Python 3.11/3.12** in *Advanced settings* | free, public, sleeps after 12 h, ephemeral disk |
| **Docker** | `docker build -t cxr-app .` then run with `PORT` | works on Render, Railway, Fly.io, HF Spaces, any VM |
| **Hugging Face Spaces** | Docker SDK, port 7860; set `STREAMLIT_SERVER_ENABLE_CORS=false` and `…_XSRF_PROTECTION=false` in Space settings only | the Hub gate works out of the box |
| **Render** | `render.yaml` blueprint, health check `/_stcore/health` | free tier sleeps after 15 min |

Sizing: ~1.2 GB installed, ~600 MB–1 GB RAM at runtime, no GPU required.
Health endpoint: `GET /_stcore/health` → `ok`.

---

## Training

The original training script trained a frozen backbone for a single epoch on
splits that nobody checked for duplicates — which is how the shipped checkpoint
ended up reading acquisition style instead of anatomy
([details](MODEL_DIAGNOSIS.md)). `train_model.py` replaces it.

```bash
python train_model.py --data chest_xray_dataset
```

What it does differently:

- **Duplicate-safe splits.** Every image is SHA-256 hashed (exact duplicates) and
  dHash fingerprinted (near duplicates); duplicates are merged into groups and a
  group is placed in exactly one split, stratified per class. Existing
  `train/val/test` folders are honoured only with `--use-existing-splits`.
- **Fine-tuning, not a frozen probe.** `--epochs-head 3` warms the head on a
  frozen backbone, then the last `--unfreeze-blocks 2` blocks are unfrozen at
  `--lr-finetune 1e-4`, with early stopping on validation macro-F1.
- **Margin augmentation.** `RandomMargin` pads training images with random
  grey/white margins, so "bright border" can no longer act as a label cue.
- **Bookkeeping.** Writes `models/efficientnet_b0_best.pth` (previous file
  backed up), `models/training_history.json` (per-epoch metrics) and
  `models/split_manifest.json` (path, class, group, hashes per image).
- `--external-test <folder>` scores a genuinely independent set at the end.

Useful flags: `--weights none` (offline/CPU smoke run), `--limit N`,
`--sampler balanced`, `--class-weights none|auto`.

---

## Evaluation and auditing

```bash
python evaluate_model.py --data chest_xray_dataset/test   # metrics, probes, plots
python evaluate_model.py --data path/to/other/hospital --tag external
python diagnose_model.py --images path/to/xrays           # anatomy vs shortcut audit
python diagnose_model.py --dataset chest_xray_dataset/test
```

`evaluate_model.py` computes accuracy, macro/weighted F1, per-class
precision/recall and the confusion matrix **from the checkpoint** — there are no
hard-coded numbers. It draws the training curves from the real history (or says
so when there is none), runs degenerate-input and white-margin probes, and
cross-checks the evaluated files against `split_manifest.json` so leakage cannot
pass silently. Outputs land in `evaluation/`:

```
evaluation_results.txt / .json   metrics, per-class report, probes, leakage verdict
training_curves.png              accuracy and loss per epoch, from the real run
confusion_matrix.png             on the evaluated set
per_class_metrics.png            precision / recall / F1 per class
robustness.png                   label flips under a white margin
```

`diagnose_model.py` answers the question that matters more than accuracy: does a
blank image get a disease label, and does adding a margin flip the prediction?

**Acceptance criteria for a new checkpoint** (all currently fail):

1. `evaluate_model.py` reports **0** leakage hits against the manifest.
2. Few white-margin flips (the shipped model flips 11/14).
3. **No disease label** for blank/noise inputs (the shipped model says
   Tuberculosis 91% for a white image).
4. `Pneumonia` actually appears as a prediction (the shipped model: 0/14).

---

## Model performance and known limitations

| item | status |
|---|---|
| Reported accuracy in `evaluation_results.txt` | **99.92%** — hand-typed, not reproducible from this repository; the file is now marked stale |
| Behaviour of the shipped checkpoint on unseen images | predicts `Tuberculosis` for blank pictures and for any radiograph with a bright margin; `Pneumonia` is almost never predicted |
| App mitigations | Stage 1 gate rejects non-radiographs; Stage 2b guard refuses to present weak answers as results |
| Fix | retrain with `train_model.py` (deduplicated, group-split, fine-tuned, margin-augmented) and re-evaluate with `evaluate_model.py` |

Other limitations:

- Trained on a small, source-homogeneous dataset; lateral views, paediatric
  films, CT and phone photos of films are all out of scope.
- Three classes only — many important findings (effusion, pneumothorax, masses,
  cardiomegaly) are not represented.
- Grad-CAM shows where the network looked, not what is diseased.
- Softmax scores are uncalibrated; the reliability guard is a presentation
  safeguard, not a statistical guarantee.
- Scan history is stored in SQLite next to `app.py`; on ephemeral hosts it resets.

---

## Dataset

No images are redistributed in this repository. Training and evaluation expect:

```
chest_xray_dataset/
├── Normal/*.png
├── Pneumonia/*.png
└── Tuberculosis/*.png
```

or the split form `chest_xray_dataset/{train,val,test}/<class>/...`. The pipeline
assembles its own leakage-safe splits from either layout.

Typical public sources for these three classes are the Kaggle
*Chest X-Ray Images (Pneumonia)* dataset and the Kaggle *Tuberculosis (TB) Chest
X-ray Database*. Check each dataset's licence before use or redistribution.

---

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

61 tests, ~7 s on CPU:

| file | covers |
|---|---|
| `test_domain_gate.py` | accept/reject rules for radiographs, photos, documents, noise, blank, CT, gradients; status mapping |
| `test_reliability.py` | confident vs low-top vs flat distributions, degenerate inputs, threshold reporting |
| `test_training_pipeline.py` | duplicate grouping (exact + near), split isolation, tiny datasets, metric maths, transforms |
| `test_accounts.py` | sign-up/sign-in, salted PBKDF2 hashing, per-user read/write/delete/clear scoping, guest writes refused, legacy ownerless rows stay hidden |
| `test_history_isolation.py` | live app via `AppTest`: a guest session reads nothing from the DB, a signed-in user sees only their scans, switching accounts swaps the history, a fresh session starts empty |
| `test_deployment_config.py` | Dockerfile/requirements/render/config consistency, secrets → environment bridge |

---

## Tech stack

| layer | choice |
|---|---|
| UI | Streamlit 1.36+ (1.69 tested) |
| Model | PyTorch 2.x + torchvision, EfficientNet-B0 |
| Gate (optional) | `huggingface_hub`, Keras 3 (torch backend), scikit-learn (Isolation Forest) |
| Image / numeric | Pillow, NumPy, pandas, OpenCV (legacy scripts only) |
| Plots | Matplotlib (Agg) |
| Reports | ReportLab (PDF) |
| Storage | SQLite |
| Tests | pytest |
| Deployment | Streamlit Community Cloud, Docker (`python:3.11-slim`), Render blueprint |

---

## Legacy scripts

These are kept from the earlier version of the project and are **not** used by
the app: `input.py` (standalone inference demo), `gradcam.py` (standalone
Grad-CAM, needs OpenCV), `visualize_preprocessing.py` (preprocessing figures),
`view_xray.py` (dataset sample viewer), `verify_dataset.py` (counts images per
split), `checkmo.py` (prints the checkpoint SHA-256), `HI.py` (empty). The
legacy `*.keras` checkpoints in `models/` are likewise unused — the app loads the
`.pth` file.

---

## Disclaimer

This project is an academic/educational prototype built for a computer-science
mini project. It is **not** a medical device, has **not** been reviewed or
cleared by any regulator, and must not be used for diagnosis, triage or treatment
decisions. Predictions may be wrong, including confidently wrong. If you have
health concerns, consult a qualified healthcare professional.

## Acknowledgements

- EfficientNet — Tan & Le, *EfficientNet: Rethinking Model Scaling for
  Convolutional Neural Networks* (2019).
- Grad-CAM — Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks
  via Gradient-based Localization* (2017).
- Domain-gate pipeline — [`FarhanKO/lung-disease-prediction`](https://huggingface.co/FarhanKO/lung-disease-prediction)
  (DenseNet121 + Isolation Forest), used only as an input-domain screen.
- Datasets — Kaggle *Chest X-Ray Images (Pneumonia)* and *Tuberculosis (TB) Chest
  X-ray Database* (see each dataset's own licence).
- Built with [Streamlit](https://streamlit.io), [PyTorch](https://pytorch.org)
  and [torchvision](https://pytorch.org/vision).

---

<sub>Author: **Sohan Kumar B** · Live demo:
[chest-x-ray-abnormalities-detection.streamlit.app](https://chest-x-ray-abnormalities-detection.streamlit.app/) ·
No licence file is included in this repository; contact the author before reuse.</sub>
