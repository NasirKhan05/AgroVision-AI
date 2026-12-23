# AgroVision AI — Intelligent Crop & Plant Disease Analysis

AgroVision AI is an end-to-end Artificial Intelligence project combining Machine Learning and Deep Learning for agricultural analysis.

It provides two primary AI capabilities:

- Tomato leaf disease classification using Deep Learning.
- Crop yield prediction using Machine Learning.

An interactive Streamlit dashboard brings together predictions, model comparisons, and evaluation analytics.

## Key Features

### 1. Tomato Disease Detection — Deep Learning

- Classifies tomato leaf images into 10 disease and healthy-leaf categories.
- Uses pretrained MobileNetV2 transfer learning.
- Includes a custom CNN for performance comparison.
- Fine-tunes MobileNetV2 to improve classification performance.
- Displays predicted classes and confidence scores.

### 2. Crop Yield Prediction — Machine Learning

- Uses a Random Forest regression model.
- Predicts crop yield using:
  - Crop type
  - Geographical area
  - Year
  - Average rainfall
  - Pesticide usage
  - Average temperature
- Displays results in hg/ha and tonnes/ha.

### 3. Model Analytics Dashboard

- Deep Learning model comparison.
- Classification report and confusion matrix.
- Training and fine-tuning history.
- Actual vs. predicted crop yield analysis.
- Prediction error distribution.
- Known-area vs. unseen-area evaluation.

## Model Performance

### Deep Learning — Tomato Disease Classification

Fine-tuned MobileNetV2 was evaluated on 3,639 test images across 10 tomato classes.

| Metric | Result |
|---|---:|
| Test Accuracy | 92.20% |
| Macro Precision | 91.04% |
| Macro Recall | 90.55% |
| Macro F1-score | 90.30% |
| Weighted F1-score | 92.17% |
| Test Images | 3,639 |

**Model comparison**

| Model | Test Accuracy | Macro F1 |
|---|---:|---:|
| Custom CNN | 81.64% | 78.50% |
| Fine-tuned MobileNetV2 | 92.20% | 90.30% |

### Machine Learning — Crop Yield Prediction

The final Random Forest model was evaluated on 5,009 records from the 2010–2013 evaluation period.

| Metric | Result |
|---|---:|
| R² Score | 0.9522 |
| MAE | 10,604.11 hg/ha |
| RMSE | 20,884.91 hg/ha |
| Test Records | 5,009 |

**Known vs. unseen geographical areas**

| Area Group | Records | MAE (hg/ha) | R² |
|---|---:|---:|---:|
| Known Areas | 4,981 | 10,439.49 | 0.9546 |
| Unseen Area (Sudan) | 28 | 39,890.21 | 0.3298 |

The results show that generalization to unseen geographical areas is more challenging.

**Evaluation note:** The crop-yield test dataset was previously used for exploratory model benchmarking. These results should not be interpreted as coming from a completely untouched test set.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | MobileNetV2, CNN |
| Machine Learning | Scikit-learn, Random Forest |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Model Storage | Keras, Joblib |
| Version Control | Git, GitHub |

## Project Architecture

```text
                    AgroVision AI
                          |
             +------------+------------+
             |            |            |
        Disease       Crop Yield    Model
        Detection     Prediction   Analytics
             |            |            |
        Input Image   Input Data   Saved Reports
             |            |            |
        Image          Random      Metrics and
     Preprocessing     Forest      Visualizations
             |            |
       MobileNetV2    Predicted Yield
             |            |
       Disease Class  Yield Estimate
             |            |
             +------------+------------+
                          |
                   Streamlit Interface
```

## Project Structure

```text
AgroVision-AI/
|
├── app/
│   ├── app.py
│   ├── utils.py
│   └── pages/
│       ├── 1_Disease_Detection.py
│       ├── 2_Crop_Yield_Prediction.py
│       └── 3_Model_Analytics.py
|
├── assets/
│   ├── styles.css
│   └── screenshots/
│       ├── dashboard.png
│       ├── disease_detection.png
│       ├── crop_yield_prediction.png
│       └── model_analytics.png
|
├── data/
│   ├── raw/
│   └── processed/
|
├── models/
│   └── crop_yield/
|
├── notebooks/
├── reports/
│   ├── dl_evaluation/
│   └── ml_evaluation/
|
├── src/
│   ├── dl/
│   ├── ml/
│   └── preprocessing/
|
├── .gitignore
├── requirements.txt
└── README.md
```

Large datasets and trained model binaries are excluded from GitHub and must be provided separately.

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

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Prepare datasets and models

The datasets and trained model files are excluded from the repository.

Obtain the required datasets and model artifacts separately, then place them in the expected project directories. Follow the paths and filenames used by the application source code.

The application cannot perform predictions until the required model files and data are available.

### 6. Run the application

```bash
python -m streamlit run app/app.py
```

Open the local URL displayed in your terminal, normally:

`http://localhost:8501`

## Application Screenshots

### Main Dashboard

![AgroVision AI Dashboard](assets/screenshots/dashboard.png)

### Tomato Disease Detection

![Disease Detection](assets/screenshots/disease_detection.png)

### Crop Yield Prediction

![Crop Yield Prediction](assets/screenshots/crop_yield_prediction.png)

### Model Analytics

![Model Analytics](assets/screenshots/model_analytics.png)

## Limitations

- Disease classification is limited to the 10 categories represented in the training dataset.
- Real-world predictions may be affected by lighting, image quality, background, and domain differences.
- A high confidence score does not guarantee a correct classification.
- Crop-yield predictions depend on the quality and coverage of historical agricultural data.
- Performance on unseen geographical areas can be significantly lower.
- This is an experimental agricultural decision-support project, not a substitute for professional agricultural assessment.

## Future Improvements

- Expand disease detection to additional crops.
- Improve generalization using diverse real-world agricultural images.
- Explore advanced CNN architectures and model optimization.
- Improve crop-yield generalization across unseen regions.
- Integrate live weather and environmental data.
- Deploy the application as a cloud-hosted agricultural AI platform.
- Add explainable AI techniques for model interpretability.

## Author

**Nasir Khan**

AI/ML Engineer | Python | Machine Learning | Deep Learning | NLP

- GitHub: [NasirKhan05](https://github.com/NasirKhan05)
- LinkedIn: [Nasir Khan](https://www.linkedin.com/in/nasir-khan-99256b338/)

---

If you find this project interesting, consider giving the repository a star!

**AgroVision AI — Bringing Artificial Intelligence to Agriculture.**