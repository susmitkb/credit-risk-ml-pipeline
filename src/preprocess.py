import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

def preprocess(df, is_train=True):
    """
    Preprocesses the dataframe.
    
    Args:
        df: Input dataframe.
        is_train: Boolean, true if processing training data (to handle target).
        
    Returns:
        X: Features
        y: Target (if is_train)
        encoders: Dictionary of fitted encoders (if is_train) or None
    """
    
    # 1. Identify Target
    target_col = 'acc_now_delinq'
    
    # Drop ID and potential leakage/useless columns
    drop_cols = ['ID', 'emp_title', 'url', 'desc'] # 'emp_title' has too many unique values
    # Also drop columns with all NaNs if any
    
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns])
    
    # Drop rows where target is missing (only for training)
    if is_train:
        df_clean = df_clean.dropna(subset=[target_col])
    
    # 2. Handle Text Columns
    # Identify object columns
    cat_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    
    # Fill missing categorical with 'Unknown'
    df_clean[cat_cols] = df_clean[cat_cols].fillna('Unknown')
    
    # 3. Handle Numerical Columns
    num_cols = df_clean.select_dtypes(include=['number']).columns.tolist()
    if is_train and target_col in num_cols:
        num_cols.remove(target_col)
    
    # Fill missing numerical with Median
    imputer = SimpleImputer(strategy='median')
    df_clean[num_cols] = imputer.fit_transform(df_clean[num_cols])
    
    # 4. Encode Categorical
    encoders = {}
    if is_train:
        for col in cat_cols:
            if df_clean[col].nunique() > 50:
                df_clean = df_clean.drop(columns=[col]) 
                # Note: We must track dropped columns to drop them in test too
                # ideally we save a 'cols_to_keep' list
            else:
                le = LabelEncoder()
                df_clean[col] = le.fit_transform(df_clean[col].astype(str))
                encoders[col] = le
    else:
        # In inference, we rely on provided encoders
        pass # We need to handle this differently. 

    # Better approach: 
    # Use a persistent list of columns and encoders.
    # For now, let's just properly return encoders and handle 'cols_to_keep'

    if is_train:
        print("Target Distribution:")
        print(df_clean[target_col].value_counts())
        
        y = df_clean[target_col]
        X = df_clean.drop(columns=[target_col])
        return X, y, encoders
    else:
        # For inference, this function needs significant changes to accept encoders.
        # But to keep it simple, we'll solve inference in predict.py by loading the training data 
        # or just saving the fitted objects.
        return df_clean

if __name__ == "__main__":
    from data_loader import load_data
    import joblib
    
    df = load_data(r"c:\Users\HP\OneDrive\Desktop\Prowess\Hackathon_Data\Hackathon_Data\Main_Data.csv")
    X, y, encoders = preprocess(df, is_train=True)
    print("Processed Shape:", X.shape)
    
    # Save artifacts
    X.to_csv("X_train.csv", index=False)
    y.to_csv("y_train.csv", index=False)
    joblib.dump(encoders, "encoders.pkl")
    # Also save the list of columns to ensure structural integrity
    joblib.dump(X.columns.tolist(), "feature_columns.pkl")
    print("Saved encoders and feature columns.")
