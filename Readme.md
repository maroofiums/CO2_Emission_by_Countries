# CO₂ Emissions Prediction & Interactive Dashboard

## Project Overview

This project focuses on building a **machine learning model** to predict **energy consumption** for countries using historical energy and CO₂ emission data.
It demonstrates the **full ML pipeline**:

* Data exploration
* Preprocessing and feature engineering
* Model training and selection
* Interactive web app using Streamlit
* Deployment-ready predictive interface

---

## Dataset

**Dataset Used:**
[CO₂ Emission by Country’s Growth and Population](https://www.kaggle.com/datasets/lobosi/c02-emission-by-countrys-grouth-and-population)

**Key Features:**

* Country
* Year
* Energy_consumption
* Energy_production
* GDP
* Population
* Energy_intensity_per_capita
* Energy_intensity_by_GDP
* CO2_emission

---

## Data Preprocessing

* One-hot encoding for categorical features: `Country` and `Energy_type`
* Scaling using `StandardScaler`
* Missing values handled using median imputation
* Train-test split for model evaluation

---

## Models Compared

| Model                           | Description               |
| ------------------------------- | ------------------------- |
| Linear Regression               | Baseline linear model     |
| K-Nearest Neighbors             | Distance-based regression |
| Decision Tree Regression        | Tree-based model          |
| Support Vector Regression (SVR) | Kernel-based regression   |
| Random Forest Regression        | Ensemble bagging approach |
| Gradient Boosting Regression    | Boosting ensemble         |
| Stacking Regressor              | Stacked ensemble          |
| Bagging Regressor               | Bagging ensemble          |

**Best-performing model:** Selected based on R² score and Mean Squared Error.

---

## Saved Artifacts

| File             | Description              |
| ---------------- | ------------------------ |
| energy_model.pkl | Trained regression model |
| scaler.pkl       | Feature scaler           |
| main.py          | Streamlit application    |
| requirements.txt | Python dependencies      |

---

## How to Run Locally

### 1. Clone the repo

```bash
git clone https://github.com/maroofiums/CO2_Emission_by_Countries.git
cd CO2_Emission_by_Countries
```

### 2. Create virtual environment and install dependencies

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run main.py
```

---

## App Features

* Interactive prediction panel for Energy Consumption
* Dropdowns for Country and Energy Type
* Input numerical features like GDP, Population, CO2 Emission, etc.
* Scales features and shows predicted value

---

## Future Improvements

* Add interactive visualizations (plots, charts)
* Deploy on Streamlit Cloud or HuggingFace Spaces
* Model explainability (feature importance / SHAP)
* Time-series forecasting using LSTM or other advanced models

---

## Links

* Dataset: [Kaggle Link](https://www.kaggle.com/datasets/maroofiums/co2-emission/code)
* Notebook / Kaggle: *([NoteBook Link](https://www.kaggle.com/code/maroofiums/co2-emission-by-countries))*
* Live Demo: *[deployed app link](https://co2emission-by-countries.streamlit.app/)*
