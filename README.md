# AgroVision AI

### Intelligent Crop Yield Prediction & Plant Disease Detection

AgroVision AI is a Machine Learning and Deep Learning project designed to explore two important agricultural challenges: crop yield prediction and plant leaf disease classification.

The project combines traditional machine learning techniques with deep learning and computer vision to develop an intelligent agricultural support system.

## Project Status

**Currently in Development**

- Initial plant disease classification experiments using Custom CNN and MobileNetV2 are complete.
- Crop yield model development is in progress.
- MobileNetV2 fine-tuning is planned.
- Streamlit application integration is in progress.

## Project Objectives

- Predict agricultural crop yield using environmental and agricultural features.
- Identify tomato leaf diseases using deep learning and image classification.
- Compare a custom CNN with a pretrained MobileNetV2 model.
- Evaluate model performance using appropriate classification and regression metrics.
- Develop an interactive application for presenting predictions and results.

## Project Modules

### 1. Crop Yield Prediction

A Machine Learning module that predicts crop yield using historical agricultural and environmental information.

**Dataset:** Crop Yield Dataset (`yield_df.csv`)

**Target variable:** `hg/ha_yield`

**Input features:**
- Area
- Crop type
- Year
- Average rainfall
- Pesticide usage
- Average temperature

**Planned algorithms:**
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Evaluation metrics:**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### 2. Plant Disease Detection

A Deep Learning module that classifies tomato leaf images into 10 categories using image classification models.

**Dataset:** PlantVillage Tomato Subset

**Image input size:** 128 × 128 pixels

**Classes:**
1. Bacterial Spot
2. Early Blight
3. Late Blight
4. Leaf Mold
5. Septoria Leaf Spot
6. Spider Mites
7. Target Spot
8. Yellow Leaf Curl Virus
9. Tomato Mosaic Virus
10. Healthy

**Models:**
- Custom Convolutional Neural Network (CNN)
- MobileNetV2 Transfer Learning

## Deep Learning Results

### Custom CNN — Test Results

| Metric | Score |
|---|---:|
| Accuracy | 81.64% |
| Macro Precision | 80.19% |
| Macro Recall | 80.25% |
| Macro F1-Score | 78.50% |
| Weighted F1-Score | 81.91% |

**Evaluation plots:**

![CNN Accuracy](reports/dl_evaluation/cnn_accuracy.png)

![CNN Loss](reports/dl_evaluation/cnn_loss.png)

![CNN Confusion Matrix](reports/dl_evaluation/cnn_confusion_matrix.png)

### MobileNetV2 — Validation Results

| Metric | Score |
|---|---:|
| Accuracy | 90.50% |
| Macro Precision | 88.12% |
| Macro Recall | 89.00% |
| Macro F1-Score | 88.23% |
| Weighted F1-Score | 90.57% |

**Evaluation plots:**

![MobileNetV2 Accuracy](reports/dl_evaluation/mobilenetv2_accuracy.png)

![MobileNetV2 Loss](reports/dl_evaluation/mobilenetv2_loss.png)

![MobileNetV2 Validation Confusion Matrix](reports/dl_evaluation/mobilenetv2_validation_confusion_matrix.png)

**Note:** The Custom CNN metrics are from the test set, whereas MobileNetV2 metrics are from the validation set. They should not be treated as a direct test-set comparison. Final model selection and test evaluation are pending.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Pillow |
| Visualization | Matplotlib, Seaborn, Plotly |
| Application | Streamlit |
| Version Control | Git, GitHub |

## Project Structure

```text
AgroVision-AI/
|
|-- app/
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- models/
|
|-- notebooks/
|
|-- reports/
|   |-- ml_evaluation/
|   |-- dl_evaluation/
|
|-- src/
|   |-- preprocessing/
|   |-- ml/
|   |-- dl/
|
|-- tests/
|
|-- requirements.txt
|-- .gitignore
|-- README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/NasirKhan05/AgroVision-AI.git
cd AgroVision-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Prepare the datasets

Download the required datasets and follow the preprocessing instructions in the source scripts.

**Dataset sources:**
- [PlantVillage Dataset](https://huggingface.co/datasets/mohanty/PlantVillage)
- [Kaggle Datasets](https://www.kaggle.com/datasets)

Raw datasets and trained model checkpoints are excluded from this Git repository because of their size.

## Limitations

- PlantVillage images are controlled dataset images and may not represent every real-world field condition.
- Leaf-group metadata is incomplete, so complete sample-level independence across dataset splits cannot be guaranteed.
- Validation accuracy does not guarantee real-world performance.
- Crop yield predictions depend on the quality and coverage of historical data.
- Model predictions should be treated as decision-support information, not definitive agricultural diagnoses.

## Future Improvements

- Complete crop yield model training and evaluation.
- Fine-tune MobileNetV2 and select the final model.
- Perform final evaluation on the held-out test dataset.
- Integrate both prediction modules into a Streamlit application.
- Improve model performance and real-world generalization.
- Deploy the application.

## Author

**Nasir Khan**

AI/ML Engineer | Python | Machine Learning | Deep Learning | Computer Vision

- GitHub: [NasirKhan05](https://github.com/NasirKhan05)
- LinkedIn: [Nasir Khan](https://www.linkedin.com/in/nasir-khan-99256b338/)