
import pandas as pd

df = pd.read_csv("outputs/cleaned_career_dataset.csv")

print("\n========== DATASET COLUMNS ==========")

for column in df.columns:
    print("\nColumn:", column)
    print("Data Type:", df[column].dtype)
    print("Unique Values:", df[column].nunique())
    print("Sample Values:")
    print(df[column].drop_duplicates().head(8).to_list())

print("\n========== CAREER CATEGORY ==========")
print(df["Career_Category"].value_counts())

print("\n========== DATASET SAMPLE ==========")
print(df.head(5).to_string())
