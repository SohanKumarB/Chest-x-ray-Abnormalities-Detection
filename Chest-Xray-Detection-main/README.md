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

_The exact libraries and frameworks used may vary between individual modules._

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
├── app.py
├── train_model.py
├── evaluate_model.py
├── gradcam.py
├── input.py
├── verify_dataset.py
├── view_xray.py
├── visualize_preprocessing.py
│
├── model.ipynb
├── tbsplit.ipynb
│
├── models/
│   ├── best_tb_model.keras
│   ├── efficientnet_b0_best.pth
│   └── final_tb_model.keras
│
├── dataset/
│
└── README.md
```

**Note:** Model weights and datasets are not included in this GitHub repository. The `models/` directory shows the expected location for locally available model files.

## 🚀 Getting Started

Follow these instructions to set up the project locally.

### Prerequisites

- Python 3.10 or compatible version.
- Git.
- Visual Studio Code or another Python IDE.
- Required Python libraries.
- Trained model weights.

### 1. Clone the Repository

```bash
git clone https://github.com/SohanKumarB/Chest-x-ray-Abnormalities-Detection.git
```

### 2. Navigate to the Project

```bash
cd Chest-x-ray-Abnormalities-Detection
cd Chest-Xray-Detection-main
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 4. Install Dependencies

Install the dependencies required by the project:

```bash
pip install streamlit tensorflow torch torchvision opencv-python numpy matplotlib pillow scikit-learn
```

### 5. Add Model Weights

Download or obtain the trained model weights separately and place the required files inside the `models/` directory.

Expected model filenames:

- `best_tb_model.keras`
- `efficientnet_b0_best.pth`
- `final_tb_model.keras`

Use the model files that match the application's implementation.

### 6. Run the Application

If the application uses Streamlit, execute:

```bash
streamlit run app.py
```

The application should open in your browser.

_Note: The installation and execution commands should be checked against the actual imports and model-loading code in the repository._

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
