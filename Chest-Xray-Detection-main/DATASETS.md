# Dataset provenance

The model was designed for three classes: **Normal**, **Pneumonia**, **Tuberculosis**.
The two public Kaggle datasets used for real training are listed below. Neither is
redistributed in this repository — download them yourself and keep them out of Git.

## 1. Chest X-Ray Images (Pneumonia)

- Source: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia (v2)
- Author/publisher: Paul Mooney / Kaggle
- Contents: 5,863 images, 2 categories (NORMAL / PNEUMONIA), JPEG
- Archive: `archive.zip`, 2.294 GB, MD5 `kwdj41gOdt6cLISeyTO11g==`
- License: Other (see the dataset description — includes the Kermany et al. cell-press paper)
- Citation: Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell, 2018

Extracted layout expected by `import_kaggle_dataset.py`:

```
raw_data/chest_xray/train/{NORMAL,PNEUMONIA}/*.jpeg
raw_data/chest_xray/test/{NORMAL,PNEUMONIA}/*.jpeg
raw_data/chest_xray/val/{NORMAL,PNEUMONIA}/*.jpeg
```

## 2. Tuberculosis Chest X-rays Images

- Source: https://www.kaggle.com/datasets/yasserhessein/tuberculosis-chest-x-rays-images (v2)
- Author/publisher: Yasir Hussein Shakir / Kaggle
- Contents: 3,008 images — 2,494 TB + 514 normal, JPEG
- Archive: `archive.zip`, 26.3 MB, MD5 `6tAsEKc9USgOwXHP3zCfBA==`
- DOI: 10.34740/kaggle/dsv/10304386
- License: CC BY-SA 4.0

Extracted file tree (folder names vary by export) must contain one folder whose name
contains `tuberculosis` (or `tb`) and one containing `normal`; the importer locates them
case-insensitively.

## Class mapping used for the merged 3-class dataset

| Class | Sources |
|---|---|
| Normal | pneumonia NORMAL + TB normal |
| Pneumonia | pneumonia PNEUMONIA |
| Tuberculosis | TB tuberculosis |

`import_kaggle_dataset.py` merges both archives, de-duplicates by SHA-256, and re-splits
stratified into `chest_xray_dataset/{train,val,test}` (seed 42). Note that the TB subset is
heavily imbalanced (2,494 TB vs 514 Normal); for a balanced run use `--balance`, otherwise
the trainer's class weighting handles the imbalance.

## Legal

Do not commit these images (or derivatives) to Git. They are for training/evaluation of this
research project only, per the licenses above.
