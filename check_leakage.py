
import pandas as pd

df = pd.read_csv("outputs/cleaned_career_dataset.csv")

print("\n========== FIELD OF INTEREST vs CAREER ==========")

table = pd.crosstab(
    df["Fields_of_Interest"],
    df["Career_Category"]
)

print(table)

print("\n========== ROW-WISE CAREER MATCH ==========")

mapping = {
    "AI/ML": "Artificial Intelligence",
    "Data Science": "Data Science",
    "Cybersecurity": "Cybersecurity",
    "Software Development": "Software Engineering"
}

df["Mapped_Interest"] = df["Fields_of_Interest"].map(mapping)

matches = (
    df["Mapped_Interest"] == df["Career_Category"]
).sum()

print("Matching Records:", matches)
print("Total Records:", len(df))
print("Match Percentage:", round(matches / len(df) * 100, 2), "%")
