import pandas as pd
import os

def inspect():
    base_path = r"c:\Users\HP\OneDrive\Desktop\Prowess\Hackathon_Data\Hackathon_Data"
    main_data_path = os.path.join(base_path, "Main_Data.csv")
    dict_path = os.path.join(base_path, "LCDataDictionary.csv")

    # Inspect Main Data Objects
    try:
        df = pd.read_csv(main_data_path, encoding='latin1')
        with open("unique_vals.txt", "w") as f:
            for col in df.select_dtypes(include='object').columns:
                f.write(f"--- {col} ---\n")
                vals = df[col].unique()
                f.write(f"Count: {len(vals)}\n")
                f.write(str(vals[:20]) + "\n\n")
        print("Unique values saved to unique_vals.txt")
    except Exception as e:
        print(f"Error reading main data: {e}")

    # Inspect Dictionary
    try:
        df_dict = pd.read_csv(dict_path, encoding='latin1')
        with open("data_dict.txt", "w") as f:
            f.write(df_dict.to_string())
        print("Dictionary saved to data_dict.txt")
    except Exception as e:
        print(f"Error reading dictionary: {e}")

if __name__ == "__main__":
    inspect()
