<<<<<<< HEAD

# ShopSense AI
## E-Commerce Purchase Intent Prediction using Explainable AI

ShopSense AI estimates whether an e-commerce browsing session
is likely to result in a purchase using machine learning.

### Features
- Data exploration and preprocessing
- Feature engineering
- Machine learning model comparison
- Purchase-intent prediction
- Model evaluation
- Explainable AI using SHAP
- Interactive Streamlit dashboard
- FastAPI prediction endpoint

### Technology
Python, Pandas, NumPy, Scikit-learn, Streamlit,
Plotly, FastAPI, Pydantic and SHAP.

### Setup

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/ShopSense-AI.git
cd ShopSense-AI
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Dataset

Obtain the UCI Online Shoppers Purchasing Intention
dataset and place the required CSV in the location
expected by the project's data-loading code.

The raw dataset is not included in this repository.

### Train

```powershell
python -m src.train
```

### Explainability

```powershell
python -m src.explain
```

### Run the dashboard

```powershell
streamlit run app.py --server.port 8503
```

### Run the API

```powershell
python -m uvicorn api.main:app --reload --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### Responsible Use

Predictions are estimates based on the training data,
not guarantees of customer behaviour.

### Author

Prasad2809
=======
# ShopSense-AI
>>>>>>> 884a77eb113d016201f1bbf03bf9dcb8c15fe548
