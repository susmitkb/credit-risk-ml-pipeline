import pandas as pd
import os

def find_target():
    path = r"c:\Users\HP\OneDrive\Desktop\Prowess\Hackathon_Data\Hackathon_Data\Main_Data.csv"
    try:
        df = pd.read_csv(path, encoding='latin1')
        with open(r"c:\Users\HP\OneDrive\Desktop\Prowess\targets.txt", "w") as f:
            f.write("Potential Binary Targets:\n")
            for col in df.columns:
                try:
                    uniques = df[col].dropna().unique()
                    if len(uniques) <= 5: # Check for low cardinality
                        f.write(f"- {col}: {sorted(uniques)}\n")
                except:
                    pass
            
            f.write("\nFirst Row Data:\n")
            f.write(df.iloc[0].to_string())
        print("Completed finding targets")

    except Exception as e:
        print(e)

if __name__ == "__main__":
    find_target()
