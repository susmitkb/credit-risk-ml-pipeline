# Credit Risk ML Pipeline

A modular Machine Learning pipeline for predicting loan delinquency. This project implements a robust workflow for credit risk assessment, moving beyond simple scripts to a structured, production-ready architecture.

## 📌 Project Overview

The goal of this project is to predict whether a loan is "Safe" or "Risky" based on financial indicators. It was developed as a solution for the Prowess Hackathon.

**Key Features:**
*   **Modular Architecture**: Logic is separated into data loading, preprocessing, training, and inference.
*   **Artifact Serialization**: Saves encoders and model objects to ensure consistent processing of new data (preventing training-serving skew).
*   **Explainability**: Includes tools to analyze feature importance and explain model decisions.
*   **Robust Preprocessing**: Handles missing values (Median imputation) and categorical data (Label Encoding) automatically.

## 📂 Repository Structure

```
├── src/                    # Source code for the pipeline
│   ├── train.py            # Model training script
│   ├── predict.py          # Inference script for generating submissions
│   ├── preprocess.py       # Data cleaning and feature engineering logic
│   ├── data_loader.py      # Utilities for loading data
│   └── explain_model.py    # Feature importance analysis
├── model.pkl               # Trained Random Forest model
├── encoders.pkl            # Serialized label encoders
├── feature_columns.pkl     # Saved list of feature names for consistency
├── Files_Explained.md      # Detailed documentation of all files
└── README.md               # Project documentation
```

## 🚀 How to Run

### 1. Setup
Make sure you have Python installed. Install dependencies:
```bash
pip install pandas numpy scikit-learn joblib openpyxl
```

### 2. Training the Model
To retrain the model from scratch (requires `Hackathon_Data/` folder):
```bash
python src/train.py
```
This will generate new `model.pkl` and `encoders.pkl` files.

### 3. Making Predictions
To generate predictions on a new dataset (e.g., `Validation_Data.xlsx`):
```bash
python src/predict.py
```
This will output `Final_Submission.csv`.

## 🧠 Model Details

*   **Algorithm**: Random Forest Classifier
*   **Target Variable**: `acc_now_delinq` (Account Now Delinquent)
*   **Preprocessing**: 
    *   Numerical: Median Imputation
    *   Categorical: Label Encoding (handles unknown categories)
*   **Class Imbalance Handling**: `class_weight='balanced'`

## 📝 Author

**Susmit Kumar**  
*   GitHub: [susmitkb](https://github.com/susmitkb)
*   Email: susmitkb@gmail.com
