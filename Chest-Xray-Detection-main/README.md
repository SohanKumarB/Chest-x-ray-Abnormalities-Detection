# 🩻 Chest X-ray Abnormalities Detection Using Deep Learning

An AI-powered medical image analysis project that explores deep learning techniques to identify abnormalities in chest X-ray images and provide visual explanations of model predictions.

## 📌 Project Overview

Chest X-ray imaging is widely used to examine lung conditions. However, interpreting medical images can be challenging and time-consuming.

This project explores the use of **Deep Learning and Explainable Artificial Intelligence (XAI)** to analyze chest X-ray images, classify abnormalities, and visualize the regions that influence model predictions.

The project uses **EfficientNet-B0** as a deep learning architecture and **Grad-CAM (Gradient-weighted Class Activation Mapping)** for visual explainability.

The goal is to develop an AI-assisted analysis system that can support research and demonstrate how deep learning can be applied to medical image analysis.

## 🎯 Objectives

- Develop a deep learning-based chest X-ray classification system.
- Explore EfficientNet-B0 for medical image classification.
- Analyze chest X-ray images to identify relevant abnormalities.
- Implement Explainable AI using Grad-CAM.
- Generate heatmaps to visualize important image regions.
- Evaluate model performance using appropriate evaluation metrics.
- Develop an accessible interface for interacting with the system.

## 🧠 Technologies Used

| Technology         | Purpose                                  |
| ------------------ | ---------------------------------------- |
| Python             | Core programming language                |
| EfficientNet-B0    | Deep learning architecture               |
| TensorFlow / Keras | Deep learning model support              |
| PyTorch            | Deep learning model support              |
| Grad-CAM           | Explainable AI and heatmap visualization |
| OpenCV             | Image processing                         |
| NumPy              | Numerical operations                     |
| Matplotlib         | Visualization                            |
| Streamlit          | Web application interface                |
| Jupyter Notebook   | Model experimentation                    |

_The Streamlit app and all CLI scripts run on PyTorch; TensorFlow/Keras is only used by the archival notebooks. OpenCV is not required._

## ⚙️ System Architecture

The project follows a general workflow:

1. **Input:** Upload a chest X-ray image.
2. **Preprocessing:** Prepare the image for model inference.
3. **Feature Extraction:** EfficientNet-B0 extracts important image features.
4. **Classification:** The trained model produces a prediction.
5. **Explainable AI:** Grad-CAM generates a heatmap highlighting influential image regions.
6. **Visualization:** Display the prediction and corresponding heatmap.
7. **Evaluation:** Analyze model performance using evaluation metrics.

## 🔬 Deep Learning Approach

### 1. EfficientNet-B0

EfficientNet-B0 is a convolutional neural network architecture designed to achieve an effective balance between model accuracy and computational efficiency.

In this project, EfficientNet-B0 is explored for extracting meaningful features from chest X-ray images and performing image classification.

Key advantages:

- Efficient feature extraction.
- Relatively lightweight architecture.
- Balanced computational requirements.
- Suitable for image classification experiments.

### 2. Explainable AI – Grad-CAM

Deep learning models can produce predictions without making their decision process easily understandable.

To improve interpretability, this project explores Grad-CAM.

Grad-CAM generates visual heatmaps that highlight image regions contributing to a model's prediction.

Benefits:

- Visualizes influential image regions.
- Helps interpret model predictions.
- Provides additional insight into model behaviour.
- Makes deep learning outputs easier to examine.

### 3. Model Evaluation

Model performance can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

These metrics help assess the classification performance of the trained model.

## 📂 Project Structure

```text
Chest-Xray-Detection/
│
├── app.py                    # Streamlit app (EfficientNet-B0 + Grad-CAM, PDF reports, history)
├── cxr.py                    # Shared inference/Grad-CAM helpers
├── pdf_report.py             # PDF report generator (reportlab)
├── history.py                # Local analysis history (SQLite, outputs/history.db)
├── verify_checkpoint.py      # Checkpoint integrity checker (size/sha256/loadability)
├── import_kaggle_dataset.py  # Merge Kaggle pneumonia + TB exports, stratified split
├── train_model.py            # CLI trainer (--pretrained/--finetune/--epochs/...)
├── evaluate_model.py         # Headless test-set evaluation + confusion matrix
├── gradcam.py                # Headless Grad-CAM CLI (no tkinter)
├── input.py                  # Preprocessing report CLI (no tkinter)
├── verify_dataset.py         # Dataset layout checker
├── view_xray.py              # Dataset preview CLI
├── visualize_preprocessing.py # Preprocessing grid figure
│
├── model.ipynb               # Author's TensorFlow/Keras experiments (archival)
├── tbsplit.ipynb             # Author's TB split notebook (archival, Windows paths)
│
├── .streamlit/config.toml    # App theme (dark, teal accent)
├── assets/banner.jpg         # App banner
├── sample_images/            # Synthetic demo x-rays (NOT real patients)
├── docs/pulmoai/             # Reported evaluation artifacts (caveats inside)
├── DATASETS.md               # Dataset provenance, licenses, MD5s
│
├── models/                   # Expected location for *.pth (git-ignored)
├── chest_xray_dataset/       # Expected dataset root (git-ignored)
└── outputs/                  # Generated figures/reports + history.db (git-ignored)
```

**Note:** Model weights and datasets are not included in this GitHub repository. The `models/` directory shows the expected location for locally available model files.

## 🚀 Getting Started

> **⚠️ Read this first:** Trained model weights (`models/efficientnet_b0_best.pth`) and the
> training dataset (`chest_xray_dataset/`) are **not included** in this repository and are not
> published as release assets. Without the checkpoint, the Streamlit app starts but cannot
> analyze images (the sidebar shows **MODEL MISSING** and explains what to do).

### Prerequisites

- Python 3.10+
- Git
- (Optional) an NVIDIA GPU for training

### 1. Clone the Repository

```bash
git clone https://github.com/SohanKumarB/Chest-x-ray-Abnormalities-Detection.git
cd Chest-x-ray-Abnormalities-Detection/Chest-Xray-Detection-main
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
.venv/bin/pip install --upgrade pip   # Windows: .venv\Scripts\pip install --upgrade pip
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) instead of the default wheels.

### 4. Provide Model Weights

Either train your own:

```bash
# Dataset must follow: chest_xray_dataset/{train,val}/{Normal,Pneumonia,Tuberculosis}/*.png
python train_model.py                          # frozen backbone, ImageNet init (as author intended)
python import_kaggle_dataset.py --pneumonia-root raw_data --tb-root raw_data  # merge Kaggle exports
python train_model.py --finetune full --epochs 10 --lr 3e-4
python train_model.py --pretrained false       # offline run: random-init backbone
```

or place a compatible checkpoint at `models/efficientnet_b0_best.pth`. It must contain the keys
`model_state_dict`, `class_names`, `class_to_idx`, `image_size`, `mean`, `std` (this is what
`train_model.py` writes and `app.py` reads).

### 5. Run the Application

```bash
streamlit run app.py
```

The app opens in your browser. To try the upload → prediction → Grad-CAM flow without any
dataset, use the three **synthetic** sample images in `sample_images/` (generated toy images —
not real patients). The sidebar lets you load them with one click.

### 6. CLI Utilities (headless)

All scripts run without a display (figures are saved to `outputs/`):

```bash
python verify_dataset.py                                   # dataset layout/counts
python visualize_preprocessing.py                           # before/after preprocessing grid
python input.py path/to/xray.png                           # preprocessing report + tensor
python gradcam.py path/to/xray.png                         # prediction + Grad-CAM figure
python evaluate_model.py                                    # test metrics + confusion matrix PNG
python view_xray.py --dataset-path chest_xray_dataset       # quick dataset preview
python train_model.py --help                                # training options
```

## 📊 Expected Output

The system is designed to demonstrate:

- Chest X-ray image input.
- AI-based classification results.
- Model prediction output.
- Grad-CAM heatmap visualization.
- Model evaluation results.

## 🌍 Applications

Potential research and educational applications include:

- Medical image classification research.
- Deep learning experimentation.
- Explainable AI demonstrations.
- Computer vision applications in healthcare.
- Academic projects involving medical image analysis.

## 🔮 Future Enhancements

- Expand classification to additional chest conditions.
- Improve model performance through further experimentation.
- Integrate additional deep learning architectures.
- Enhance Grad-CAM visualization.
- Improve the user interface and dashboard.
- Explore deployment and cloud-based inference.
- Add automated image-quality assessment.

## 🙏 Credits & Acknowledgements

- **Siddharth ([@siddharthh7t2-ship-it](https://github.com/siddharthh7t2-ship-it))** — teammate working on the same topic ("PulmoAI"). Reported evaluation artifacts are preserved in `docs/pulmoai/` with caveats; ideas for PDF reports and local analysis history were adopted (re-implemented cleanly in `pdf_report.py` / `history.py`). His trained checkpoint may be used with his permission; it is not committed to Git by default.
- Datasets: Chest X-Ray Images (Pneumonia) and Tuberculosis Chest X-rays Images (see `DATASETS.md` for sources, licenses and MD5s).

## ⚠️ Disclaimer

This project is developed for educational and research purposes only.

It is not a clinically validated diagnostic system and must not be used as a substitute for professional medical evaluation, diagnosis, or treatment.

AI predictions may be incorrect and should not be used to make medical decisions.

## 👨‍💻 Author

**Sohan Kumar B.**

Computer Science and Engineering Student

GitHub: [@SohanKumarB](https://github.com/SohanKumarB)

Project Repository: [Chest X-ray Abnormalities Detection](https://github.com/SohanKumarB/Chest-x-ray-Abnormalities-Detection)

## ⭐ Support

If you find this project interesting, consider giving the repository a star ⭐ on GitHub.

Contributions, suggestions, and feedback are welcome!

---

**Built with Python, Deep Learning, EfficientNet-B0 and Explainable AI.**
