# Project File Guide

This document explains the purpose of every file in the Prowess Hackathon solution.

## 1. Source Code (`src/`)
These are the Python scripts that run the logic.

*   **`data_loader.py`**:
    *   **Purpose**: Handles reading data from different formats (CSV, Excel).
    *   **Why**: We needed to support both the initial `Main_Data.csv` (Latin1 encoded) and the validation `Validation_Data.xlsx` (Excel format). This script hides that complexity from the other files.

*   **`preprocess.py`**:
    *   **Purpose**: Cleans the raw data and prepares it for the model.
    *   **What it does**: 
        *   Fills missing numbers with the median.
        *   Fills missing text with "Unknown".
        *   Converts text categories into numbers (Label Encoding).
        *   **Crucial Feature**: It saves the "rules" (encoders) so we can apply the exact same translation to new data later.

*   **`train.py`**:
    *   **Purpose**: Trains the machine learning model.
    *   **What it does**: Reads the cleaned data, builds a `RandomForestClassifier`, and saves the trained brain to `model.pkl`. It also prints accuracy metrics.

*   **`predict.py`**:
    *   **Purpose**: The "Solver". It generates the final submission file.
    *   **What it does**: Loads the trained model (`model.pkl`), cleans a *new* file (like `Validation_Data.xlsx`) using the saved rules, and writes the `Final_Submission.csv`.

*   **`explain_model.py`**:
    *   **Purpose**: Explains *why* the model makes its decisions.
    *   **What it does**: Extracts the "Feature Importances" from the model to show which variables (like delinquency history) matter most.

*   **`find_target.py` / `inspect_data.py`**:
    *   **Purpose**: Detective work scripts.
    *   **Why**: We used these early on to search the data dictionary and column lists to discover that `acc_now_delinq` was our target variable.

## 2. Saved Models & Artifacts (Root Folder)
These are the "Brains" and "Memory" of the project.

*   **`model.pkl`**:
    *   The saved Random Forest model. This determines if a loan is Safe (0) or Risky (1).
*   **`encoders.pkl`**:
    *   The dictionary of translators. If "California" was turned into the number `5` during training, this file ensures "California" is also `5` during testing.
*   **`feature_columns.pkl`**:
    *   A cheat sheet of the 90+ columns the model expects, in the exact order.

## 3. Data & Outputs
*   **`Hackathon_Data/`**: The folder containing the initial training data.
*   **`Validation_Data.xlsx`**: The test file received at 7:00 PM.
*   **`test_submission.csv`**: A practice run we did on the training data to make sure our code worked.
*   **`Final_Submission.csv`**: **THE FINAL RESULT**. This is what you must email. It contains predictions for the validation data.
*   **`importance_report.txt`**: A text file listing the top factors driving the model (Delinquency history, etc.).
