import pandas as pd
import joblib
import numpy as np
import os
try:
    from src.preprocess import preprocess
except ImportError:
    from preprocess import preprocess

def safe_transform(le, col_data):
    """Transforms a column using LabelEncoder, handling unseen labels."""
    classes = list(le.classes_)
    # Map unseen to the first class (or 'Unknown' if we had it)
    # Better: Use a dict lookup
    mapping = {label: i for i, label in enumerate(classes)}
    default_val = mapping.get('Unknown', 0) # specific fallback or 0
    
    return col_data.apply(lambda x: mapping.get(str(x), default_val))

def predict(input_path, output_path="submission.csv"):
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        return

    # Load artifacts
    try:
        clf = joblib.load("model.pkl")
        encoders = joblib.load("encoders.pkl")
        feature_cols = joblib.load("feature_columns.pkl")
    except Exception as e:
        print(f"Error loading model artifacts: {e}")
        return

    # Load and basic preprocess (cleaning)
    try:
        from src.data_loader import load_data
    except ImportError:
        from data_loader import load_data
        
    df_raw = load_data(input_path)
    
    # Store ID if exists for submission
    ids = df_raw['ID'] if 'ID' in df_raw.columns else df_raw.index
    
    # Run preprocess in inference mode (returns cleaned df but not encoded)
    df_clean = preprocess(df_raw, is_train=False)
    
    # Apply encoding
    for col, le in encoders.items():
        if col in df_clean.columns:
            df_clean[col] = safe_transform(le, df_clean[col])
    
    # Ensure columns match training
    # Add missing cols as 0
    for col in feature_cols:
        if col not in df_clean.columns:
            df_clean[col] = 0
            
    # Reorder columns
    X_pred = df_clean[feature_cols]
    
    # Predict
    preds = clf.predict(X_pred)
    # scores = clf.predict_proba(X_pred)[:, 1] # If binary
    
    # Check if multiclass
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_pred)
        # If binary, take class 1. If multiclass, maybe max prob?
        # Manual says "target output and scores".
        # If acc_now_delinq is target, it has values 0, 1, 2, 3...
        # Score might be the probability of the predicted class?
        scores = np.max(probs, axis=1)
    else:
        scores = np.ones(len(preds))

    # Create submission
    submission = pd.DataFrame({
        'ID': ids,
        'Target': preds,
        'Scores': scores
    })
    
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")

if __name__ == "__main__":
    # Final Prediction
    val_path = r"c:\Users\HP\OneDrive\Desktop\Prowess\Validation_Data.xlsx"
    predict(val_path, "Final_Submission.csv")
