import joblib
import pandas as pd
import numpy as np

def explain():
    try:
        clf = joblib.load("model.pkl")
        feature_cols = joblib.load("feature_columns.pkl")
        
        # Get feature importances
        importances = clf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        with open("importance_report.txt", "w") as f:
            f.write("\nTop 15 Factors Influencing Confidence (Feature Importance):\n")
            f.write("-" * 60 + "\n")
            f.write(f"{'Feature Name':<35} | {'Importance':<10}\n")
            f.write("-" * 60 + "\n")
            
            for i in range(15):
                idx = indices[i]
                f.write(f"{feature_cols[idx]:<35} | {importances[idx]:.4f}\n")
        print("Report saved to importance_report.txt")
            
    except Exception as e:
        print(f"Error explaining model: {e}")

if __name__ == "__main__":
    explain()
