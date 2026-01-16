import pandas as pd
import os

def load_data(filepath):
    """Loads dataset from a given filepath."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    try:
        if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
            return pd.read_excel(filepath)
        try:
            return pd.read_csv(filepath, encoding='utf-8')
        except UnicodeDecodeError:
            print(f"UTF-8 failed, trying latin1 for {filepath}")
            return pd.read_csv(filepath, encoding='latin1')
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        raise

if __name__ == "__main__":
    # Test loading
    base_path = r"c:\Users\HP\OneDrive\Desktop\Prowess\Hackathon_Data\Hackathon_Data"
    main_data_path = os.path.join(base_path, "Main_Data.csv")
    
    try:
        df = load_data(main_data_path)
        print("Successfully loaded Main_Data.csv")
        print(f"Shape: {df.shape}")
        with open(r"c:\Users\HP\OneDrive\Desktop\Prowess\cols.txt", "w") as f:
            f.write("\n".join(df.columns))
        print("Columns saved to cols.txt")
        print("Head:\n", df.head())
    except Exception as e:
        print(f"Error: {e}")
