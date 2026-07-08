# CTR Prediction

## Overview
This project provides a Click-Through Rate (CTR) Prediction Dashboard. Built as a modular, production-quality web application, it encapsulates a robust preprocessing pipeline and an XGBoost machine learning model to predict the probability of a user clicking on an advertisement based on their demographic profile and browsing behavior.

## Streamlist photos
![Dashboard Form](assets/dashboard_form.png)
*A sleek, dark-themed interface for entering user demographics and browsing behavior.*

![Prediction Results](assets/dashboard_results.png)
*Real-time CTR prediction probability and feature contributions (SHAP values).*

## Features
- **Interactive Web UI**: Clean and professional Streamlit interface with a premium dark-themed design.
- **Real-Time Inference**: Predicts the likelihood of an ad click based on user parameters instantly.
- **Model Explainability**: Displays dynamic Feature Contributions (SHAP values) to help users understand which factors push the click probability up or down.
- **Data Validation & Modularity**: Built with robust architecture separating UI components, preprocessing logic, and model inference.
- **Performance Caching**: Employs Streamlit caching for instant model and artifact loading to ensure a seamless user experience.

## Tech Stack
- **Python**: Core programming language.
- **Streamlit**: Web framework for building the interactive dashboard and UI components.
- **XGBoost**: Gradient boosted decision trees model used for CTR prediction.
- **Plotly**: Library for rendering interactive, high-quality feature contribution charts.
- **Other Libraries**: Numpy, Pandas, Matplotlib, Seaborn, Scikit-learn.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/pawaskar-shreya/ctr.git
   cd ctr
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Run
To run the Streamlit dashboard locally, execute the following command from the root directory of the project:

```bash
streamlit run app.py
```
Then, open the provided local URL (usually `http://localhost:8501`) in your web browser.

## Model
The core predictive model is an **XGBoost Classifier**, which has been trained on a subset of an Advertising Dataset (10,000 records). 

**Input Features Used:**
- Gender
- Country
- Daily Time on Site (minutes)
- Age
- Area Income ($)
- Daily Internet Usage (minutes)
- Hour of Day
- Day of Week

The model was deliberately trained on a reduced, interpretable feature set. High-cardinality and near-unique fields (like City and Ad Topic Line) were excluded as they carry no generalizable signal across unseen impressions.

## Performance
The XGBoost model yields the following performance metrics on the validation dataset:
- **Validation AUC**: 0.9341
- **Log Loss**: 0.3321
- **Accuracy**: 86.25%
- **Baseline Dataset CTR**: 49.17%
