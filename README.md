# 🛍️ ShopSense AI
### E-Commerce Purchase Intent Prediction using Explainable AI

<p align="center">
  An end-to-end machine learning project that analyses online shopping sessions, predicts customer purchase intent, and explains the factors influencing model predictions.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
  <img src="https://img.shields.io/badge/Frontend-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi" />
  <img src="https://img.shields.io/badge/Explainable%20AI-XAI-purple" />
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow" />
</p>

---

## 🌐 Project Links

| Resource | Link |
|---|---|
| GitHub Repository | https://github.com/Prasad2809/ShopSense-AI |
| Live Dashboard | [Add your deployed Streamlit URL] |
| API Documentation | [Add your deployed API /docs URL] |
| Project Report | [Add report link if published] |

## 📌 1. Project Overview

ShopSense AI is an end-to-end data science and machine learning application designed to predict whether an online shopping visitor is likely to complete a purchase.

The application analyses customer browsing behaviour, session activity, visitor characteristics, and other behavioural features to estimate purchase intent.

Beyond generating predictions, the project aims to make machine learning results understandable through Explainable AI (XAI) techniques and an interactive analytics dashboard.

The system combines data preprocessing, exploratory data analysis, model experimentation, evaluation, prediction services, and interactive visualisation in one application.

## 🎯 2. Problem Statement

E-commerce platforms collect large amounts of browsing data, but understanding which sessions are associated with purchasing behaviour can be challenging.

This project explores how machine learning can identify patterns in customer sessions and estimate purchase intent.

The main objectives are:

- Analyse customer browsing and session behaviour.
- Identify behavioural patterns associated with purchases.
- Build and compare classification models.
- Evaluate performance using appropriate classification metrics.
- Explain model predictions using feature importance and explainability techniques.
- Present analytical insights through an interactive dashboard.

## ✨ 3. Key Features

### 📊 Interactive Analytics Dashboard
- Dataset overview and key performance indicators.
- Customer behaviour analysis.
- Purchase conversion analysis.
- Monthly and visitor-type comparisons.
- Interactive charts and filters.

### 🤖 Machine Learning
- Data preprocessing and feature engineering.
- Multiple classification algorithms.
- Cross-validation and model comparison.
- Purchase probability estimation.
- Model evaluation and performance reporting.

### 🔍 Explainable AI
- Global feature importance.
- Individual prediction explanations.
- Identification of important behavioural variables.
- Visual interpretation of model outputs.

### ⚡ Prediction Interface
- Customer session input.
- Purchase intent prediction.
- Predicted probability display.
- Model-generated insights.

### 🔌 REST API
- FastAPI-based backend.
- Structured prediction requests and responses.
- Automatic interactive API documentation.

## 🧰 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Explainable AI | Permutation Importance, SHAP (if implemented) |
| Dashboard | Streamlit |
| Backend API | FastAPI, Uvicorn |
| Model Persistence | Joblib |
| Development | VS Code, Jupyter Notebook |
| Version Control | Git, GitHub |
| Automation | GitHub Actions |
| Dashboard Hosting | Streamlit Community Cloud |

## 📂 5. Project Structure

```text
ShopSense-AI/
│
├── app.py
├── api.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── online_shoppers_intention.csv
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_experiments.ipynb
│   └── 04_explainable_ai.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── train.py
│   └── explain.py
│
├── models/
│   └── purchase_intent_model.joblib
│
├── reports/
│   ├── EDA_REPORT_TEMPLATE.md
│   ├── MODEL_EVALUATION_TEMPLATE.md
│   ├── model_metrics.json
│   └── permutation_importance.csv
│
├── tests/
│
└── .github/
    └── workflows/
        └── python-checks.yml
```

*Note: This is the intended project structure. Update it to reflect the files actually present in your repository.*

## 📁 6. Dataset

The project uses the Online Shoppers Purchasing Intention dataset associated with the UCI Machine Learning Repository.

The dataset contains session-level information about online shopping behaviour.

### Main features

| Feature | Description |
|---|---|
| Administrative | Administrative pages visited |
| Administrative_Duration | Time spent on administrative pages |
| Informational | Informational pages visited |
| Informational_Duration | Time spent on informational pages |
| ProductRelated | Product-related pages visited |
| ProductRelated_Duration | Time spent on product pages |
| BounceRates | Bounce rate |
| ExitRates | Exit rate |
| PageValues | Page value |
| SpecialDay | Proximity to a special day |
| Month | Month of the session |
| OperatingSystems | Operating system category |
| Browser | Browser category |
| Region | Visitor region category |
| TrafficType | Traffic source category |
| VisitorType | Visitor type |
| Weekend | Whether the visit occurred on a weekend |
| Revenue / Converted | Purchase outcome target |

Dataset source: https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

## ⚙️ 7. Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. Dataset loading and validation.
2. Exploratory data analysis.
3. Missing-value and data-quality checks.
4. Categorical and numerical feature preprocessing.
5. Train-test splitting.
6. Cross-validation.
7. Classification model training.
8. Model comparison.
9. Evaluation on held-out test data.
10. Model persistence.
11. Prediction and explainability.
12. Dashboard integration.

### Models explored

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting

The final model should be selected using validation results and held-out test performance, not accuracy alone.

### Evaluation metrics

- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision / PR-AUC
- Confusion Matrix

## 📈 8. Model Evaluation

Add your actual final test-set results here after completing training.

| Model | Precision | Recall | F1-score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | TBD | TBD | TBD | TBD | TBD |
| Decision Tree | TBD | TBD | TBD | TBD | TBD |
| Random Forest | TBD | TBD | TBD | TBD | TBD |
| Extra Trees | TBD | TBD | TBD | TBD | TBD |
| Gradient Boosting | TBD | TBD | TBD | TBD | TBD |

*Do not use cross-validation average precision as a substitute for held-out test results.*

## 🧠 9. Explainable AI

ShopSense AI aims to provide transparency into the factors influencing model predictions.

The explainability component includes:

- Feature importance analysis.
- Permutation-based feature importance.
- Individual prediction explanations.
- SHAP-based explanations, if enabled and validated.

The purpose is to help users understand which session characteristics influence the model's output.

## 🖥️ 10. Installation and Setup

### Prerequisites

- Python 3.12 recommended.
- Git.
- Visual Studio Code.
- A GitHub account.

### Clone the repository

```bash
git clone https://github.com/Prasad2809/ShopSense-AI.git
cd ShopSense-AI
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configure the dataset

Place the dataset in the expected location:

```text
data/raw/online_shoppers_intention.csv
```

Ensure the dataset columns match the preprocessing code. The application should support the target column name used in the supplied dataset.

### Train the model

```powershell
python -m src.train
```

### Generate explainability outputs

```powershell
python -m src.explain
```

### Launch the dashboard

```powershell
streamlit run app.py
```

Open the local dashboard at:

http://localhost:8503/

*Use the port shown in your Streamlit terminal if it differs.*

## 🔌 11. API Documentation

The project includes a FastAPI backend for exposing machine learning functionality through REST endpoints.

Start the API locally:

```powershell
python -m uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Interactive documentation:

http://127.0.0.1:8000/docs

Alternative documentation:

http://127.0.0.1:8000/redoc

API routes and request schemas depend on the implementation in the API source file.

## 🚀 12. Deployment

### Dashboard Deployment — Streamlit Community Cloud

1. Push the project to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Connect the GitHub repository.
4. Select the `main` branch.
5. Set `app.py` as the main file.
6. Configure the Python version and dependencies.
7. Deploy the application.
8. Add the resulting public URL to this README.

Deployment platform:

https://share.streamlit.io/

### API Deployment

The FastAPI backend can be hosted separately on a Python-compatible hosting platform.

After deployment, update the API URL in the dashboard configuration and enable appropriate CORS settings if the frontend and backend use different origins.

### GitHub Actions

GitHub Actions is used to automate code checks.

Workflow location:

```text
.github/workflows/python-checks.yml
```

The workflow runs on pushes and pull requests targeting `main`.

It checks Python syntax and runs available automated tests.

View workflow executions in the repository's Actions tab:

https://github.com/Prasad2809/ShopSense-AI/actions

### GitHub Pages

GitHub Pages is suitable for an optional static project portfolio or landing page. It does not directly host the Python Streamlit application.

## 📸 13. Dashboard Screenshots

Add screenshots of your actual running application here.

Suggested screenshots:

1. Dashboard overview.
2. Customer analytics.
3. Purchase prediction interface.
4. Model performance comparison.
5. Explainability visualisation.
6. FastAPI Swagger documentation.

Example:

```markdown
![Dashboard Overview](docs/images/dashboard-overview.png)
```

## 🔮 14. Future Improvements

- Advanced model optimisation and hyperparameter tuning.
- SHAP-based local and global explanations.
- Improved prediction monitoring.
- Additional customer segmentation analysis.
- Automated model evaluation.
- API and dashboard integration.
- Model version tracking.
- Additional testing and deployment automation.

## 👨‍💻 15. Author

**Prasad P. Shinde**

Computer Engineering | Machine Learning | Data Science | AI

GitHub: https://github.com/Prasad2809

## 📄 16. Disclaimer

This project is developed for educational and portfolio purposes. Predictions are model estimates based on historical session data and should not be interpreted as guarantees of actual customer purchasing behaviour.

---

<p align="center">
  Built with Python, Machine Learning and Explainable AI.
</p>
