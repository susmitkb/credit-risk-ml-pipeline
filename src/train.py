import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

def train():
    # Load processed data
    X = pd.read_csv("X_train.csv")
    y = pd.read_csv("y_train.csv").values.ravel()
    
    print("Data loaded.")
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', n_jobs=-1)
    clf.fit(X_train, y_train)
    print("Training complete.")
    
    # Evaluate
    y_pred = clf.predict(X_val)
    print("Validation Results:")
    print(classification_report(y_val, y_pred))
    print(f"Accuracy: {accuracy_score(y_val, y_pred)}")
    
    # Save model
    joblib.dump(clf, "model.pkl")
    print("Model saved to model.pkl")

if __name__ == "__main__":
    train()
