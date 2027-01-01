# Why the app always answers "Tuberculosis"

**Short version:** the checkpoint in `models/efficientnet_b0_best.pth` is not
reading lung pathology. It separates the three classes mainly by *how the
image is framed and exposed* — above all by bright/white background around the
film. Upload a pneumonia X-ray with a white margin (a scan, a screenshot, a
browser copy) and the head fires "Tuberculosis". The pneumonia logit is almost
never the winner for any image.

The 99.92% accuracy in `evaluation_results.txt` therefore does not describe
images like the ones you upload; it describes near-duplicates of the training
images (see [Root causes](#root-causes)).

Reproduce everything below with:

```bash
python diagnose_model.py --images path/to/your/xrays
python diagnose_model.py --dataset chest_xray_dataset/test   # if you have the data
```

---

## 1. Evidence

### 1.1 The pneumonia class is effectively dead

14 public radiographs (4 pneumonia, 5 normal, 5 tuberculosis), run through the
shipped checkpoint with the app's exact preprocessing:

| truth | n | predicted Normal | predicted Pneumonia | predicted TB |
|---|---|---|---|---|
| Pneumonia | 4 | 3 | **0** | 1 |
| Normal | 5 | 5 | **0** | 0 |
| Tuberculosis | 5 | 5 | **0** | 0 |

Mean softmax for Pneumonia over all 14 images: **0.020**. Across 336
brightness/contrast variants of those images the highest Pneumonia probability
observed was 0.57, and it never beat the other classes in the actual uploads.

### 1.2 The model answers a disease for empty pictures

| input | prediction |
|---|---|
| all white 224×224 | **Tuberculosis 91%** |
| all black | **Tuberculosis 74%** |
| flat grey | **Tuberculosis 76%** |
| random noise | **Tuberculosis 64%** |

A model that is 91% sure a blank image shows tuberculosis is not using
anatomy — there is none in the input.

### 1.3 "Tuberculosis" is really a white-margin detector

Same 14 images, with a white margin pasted around them (what a scan, a phone
photo or a web screenshot looks like):

| added white margin | mean P(TB) | images flipped to TB |
|---|---|---|
| none | 0.152 | 1 / 14 |
| 5% per side | 0.347 | 5 / 14 |
| 10% per side | 0.484 | 8 / 14 |
| 25% per side | 0.676 | 11 / 14 |

Dose-response, monotonic, and it happens to normal chests as well. That is a
shortcut feature, not a lesion.

### 1.4 Other nuisance changes barely matter

brightness ±25%, contrast +40%, 4° rotation, JPEG q35 and horizontal flip move
the output far less than the white margin does. The head is tracking global
background/exposure, not texture.

---

## 2. Root causes

1. **Dataset leakage → the 99.9% number is not real.**
   `train_model.py` builds `ImageFolder` splits from `chest_xray_dataset/`
   without hashing for duplicates and without patient-level grouping. The
   dataset combines Kaggle *chest_xray* (Normal/Pneumonia) with the Kaggle
   *TB chest X-ray database*, and those sources contain many near-duplicates
   and multiple views per patient. With duplicates spread across
   train/val/test, a shallow head reaches ~100% while learning nothing
   transferable. Published 3-class CXR results on genuinely unseen images sit
   far lower (~80–90%). This is an inference from the numbers — verify it in
   one command:

   ```bash
   python - <<'PY'
   import hashlib, pathlib, collections
   root = pathlib.Path("chest_xray_dataset")
   seen = collections.defaultdict(list)
   for p in root.rglob("*"):
       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
           seen[hashlib.md5(p.read_bytes()).hexdigest()].append(str(p))
   dupes = {h: v for h, v in seen.items() if len({str(pathlib.Path(x).parts[1]) for x in v}) > 1}
   print(f"exact duplicates spanning more than one split: {len(dupes)}")
   PY
   ```

2. **A frozen backbone plus 1 epoch (`train_model.py:19`, `:112`).**
   Every feature parameter has `requires_grad = False`, so only the 1280→3
   linear head is trained, for a single epoch. That model can only separate
   classes by whatever coarse global statistics already separate them in
   ImageNet feature space — brightness, contrast, framing, source of the film.
   That is exactly the shortcut in §1.3.

3. **Class weighting on an unbalanced set amplifies the shortcut.**
   `class_weights` are computed with `len(dataset) / (n_classes * count)`,
   giving the smallest class (Tuberculosis, ~104 test images) a much larger
   weight. Combine that with leakage and the head learns "TB = the unusual
   acquisition style", which is why TB is the class that fires on blank/white
   images.

4. **Reported metrics do not come from the shipped checkpoint.**
   `evaluate_model.py:54-57` contains *hard-coded* history:
   `epochs = [1,2,3,4,5]`, `train_accuracy = [96.25, ...]`,
   `val_accuracy = [98.59, ...]`, and the four charts (`performance_*.png`)
   are drawn from those literals. `train_model.py` trains **one** epoch, so
   that five-epoch curve cannot be produced by the code in this repo.
   `evaluation_results.txt` (99.92%, confusion matrix with 1016 images) is
   likewise hand-copied, not generated by a script here.

5. **No out-of-distribution guard between the gate and the classifier.**
   Stage 1 rejects non-radiographs, but nothing checks whether the classifier
   itself is out of its depth (blank-ish input, extreme exposure, unseen
   source). The app then renders a confident-looking percentage.

---

## 3. What to do

### Now (minutes)

* Treat any Tuberculosis output as unreliable. It is currently a
  background-brightness detector.
* Crop uploads to the lung field (remove black/white margins) before
  uploading — this alone changes the answer on ~2 of 3 images, which tells you
  how unstable the decision is.
* Run `python diagnose_model.py --images <folder>` after every retrain and
  require: no disease label on blank/noise images, and a stable label under
  the white-margin probe.

### Short term (the actual fix — implemented in §4; you supply the dataset)

1. **Clean the splits.**
   * MD5/SHA-256 every file, drop duplicates across all classes.
   * Group by patient where the source metadata allows it; split by patient,
     not by file.
   * Keep an *external* test set from a different source than training.

2. **Fine-tune instead of training a frozen linear head.**
   * Unfreeze the last 2–3 EfficientNet blocks (`features[-3:]`) with a small
     LR (1e-5 … 1e-4) on top of a frozen base.
   * 8–15 epochs, cosine or plateau schedule, early stopping on macro-F1.
   * Keep augmentation: rotation ±10°, zoom ±10%, brightness/contrast jitter,
     plus **pad/crop to random margins** so background style is explicitly
     varied — that removes the shortcut seen in §1.3.
   * Recompute class weights per split, or use balanced sampling.

3. **Make the evaluation honest.**
   * Delete the hard-coded arrays in `evaluate_model.py`; load a
     `training_history.json` written by the trainer instead, and fail loudly if
     it is missing.
   * Report per-class recall/precision and the confusion matrix on the
     *external* set, plus the blank/noise and white-margin probes.

4. **Add a guard in the app.** *Implemented* — see `reliability.py`. If the
   classifier's top probability is below `PULMOAI_CONFIDENCE_FLOOR` (default
   0.60) or its normalised entropy is above `PULMOAI_ENTROPY_CEILING` (default
   0.85), the UI shows "PREDICTION • INCONCLUSIVE / best guess", withholds the
   category guidance, and the TXT/PDF reports carry a "RELIABILITY CHECK
   FAILED" line. Thresholds are echoed in the UI so the reader sees what was
   applied.

---

## 4. Implemented tooling

`train_model.py` and `evaluate_model.py` have been rewritten so the fixes above
are the default behaviour.

### Retrain

```bash
python train_model.py --data chest_xray_dataset
```

* Hashes every image (SHA-256) and perceptually hashes it (dHash) so exact and
  near duplicates are merged into one group; a group is placed in exactly one
  split, so the same picture can never be trained on and tested on. Existing
  `train/` `val/` `test/` folders are only honoured with
  `--use-existing-splits`; the default re-splits everything from scratch.
* Freezes the backbone for `--epochs-head` epochs, then unfreezes the last
  `--unfreeze-blocks` blocks (default 2) and continues at `--lr-finetune`
  (default 1e-4), early-stopping on validation macro-F1.
* Adds `RandomMargin`: random grey/white padding around training images, which
  removes the "bright border ⇒ Tuberculosis" shortcut measured above.
* Writes `models/efficientnet_b0_best.pth` (same format the app loads, with the
  old file backed up first), `models/training_history.json` (per-epoch metrics)
  and `models/split_manifest.json` (which image went to which split, with hashes
  so leakage can be proven later).
* `--external-test <folder>` scores a genuinely independent set after training.

Useful flags: `--weights none` (offline/CPU smoke runs), `--limit N` (a quick
pass per class), `--sampler balanced`, `--class-weights none`.

### Evaluate

```bash
python evaluate_model.py --data chest_xray_dataset/test
python evaluate_model.py --data path/to/other/hospital --tag external
```

* Computes accuracy, macro/weighted F1, per-class precision/recall and the
  confusion matrix from the checkpoint — no hard-coded arrays anywhere.
* Draws the training curves from `training_history.json` (or from the history
  embedded in the checkpoint) and says so explicitly when no history exists.
* Runs the degenerate-input and white-margin probes and writes `robustness.png`.
* Cross-checks the evaluated images against `split_manifest.json` and reports
  exact/near duplicates of training images, so an optimistic number cannot pass
  silently.
* Writes `evaluation/evaluation_results.{txt,json}` plus
  `training_curves.png`, `confusion_matrix.png`, `per_class_metrics.png`,
  `robustness.png`.

The old `evaluation_results.txt` in the repo root is now marked stale at the
top; it is kept only for comparison.

### Reliability guard (Stage 2)

`reliability.py` holds the only decision about showing a class as a result:

| condition | outcome |
|---|---|
| top probability >= 0.60 and normalised entropy <= 0.85 | result shown normally, with a note that softmax scores are uncalibrated |
| top probability < 0.60 | "inconclusive", best guess labelled as such |
| normalised entropy > 0.85 | "inconclusive", distribution reported as flat |

Both limits are environment overridable (`PULMOAI_CONFIDENCE_FLOOR`,
`PULMOAI_ENTROPY_CEILING`) and are printed under the probability bars. The guard
is a presentation safeguard, not a substitute for retraining: the old checkpoint
was 91% confident on a blank image, which no threshold can fix.

### Acceptance criteria for the new checkpoint

Anyone can check the result without trusting a number:

1. `evaluate_model.py` on the held-out split reports 0 leakage hits.
2. `robustness.png` shows few white-margin flips (the old model flipped 11/14).
3. `diagnose_model.py` gives **no disease** for blank/noise inputs.
4. Pneumonia appears as a prediction at all — it was 0/14 on the old model.

## 5. Files referenced

| file | role |
|---|---|
| `diagnose_model.py` | the audit script used for every table above |
| `models/efficientnet_b0_best.pth` | the checkpoint being audited (3-class head, frozen ImageNet backbone) |
| `train_model.py` | leakage-safe fine-tuning (rewritten) |
| `evaluate_model.py` | honest evaluation + robustness and leakage checks (rewritten) |
| `evaluation_results.txt` | original hand-typed numbers, now marked stale |
| `app.py` | inference and Grad-CAM at `predict_with_gradcam` |
