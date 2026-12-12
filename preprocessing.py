import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset9000.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "cleaned_career_dataset.csv"

print("\n========== CAREERPATH AI (8 IT FIELDS) ==========")
if not DATASET_PATH.exists():
    print("ERROR: Dataset file not found at:", DATASET_PATH)
    raise SystemExit

df = pd.read_csv(DATASET_PATH)
df.columns = [c.strip() for c in df.columns]

target_col = "Role" if "Role" in df.columns else df.columns[-1]
df = df.drop_duplicates().copy()

for col in df.columns:
    df[col] = df[col].fillna("Beginner").astype(str).str.strip()

role_to_eight_fields = {
    # 1. Artificial Intelligence
    "ai ml specialist": "Artificial Intelligence",
    "ai/ml specialist": "Artificial Intelligence",
    "ai engineer": "Artificial Intelligence",
    "machine learning engineer": "Artificial Intelligence",

    # 2. Data Science
    "data scientist": "Data Science",
    "data analyst": "Data Science",

    # 3. Cybersecurity
    "cyber security specialist": "Cybersecurity",
    "cybersecurity specialist": "Cybersecurity",
    "information security specialist": "Cybersecurity",

    # 4. Software Engineering
    "software developer": "Software Engineering",
    "software engineer": "Software Engineering",
    "software tester": "Software Engineering",
    "application support engineer": "Software Engineering",
    "api specialist": "Software Engineering",

    # 5. Database Administration
    "database administrator": "Database Administration",
    "dba": "Database Administration",

    # 6. Network Engineering
    "networking engineer": "Network Engineering",
    "network engineer": "Network Engineering",
    "network security engineer": "Network Engineering",

    # 7. Business Analysis
    "business analyst": "Business Analysis",
    "business systems analyst": "Business Analysis",

    # 8. Project Management
    "project manager": "Project Management",
    "it project manager": "Project Management"
}

df["Career_Category"] = (
    df[target_col]
    .str.lower()
    .str.strip()
    .map(role_to_eight_fields)
)

df = df[df["Career_Category"].notna()].copy()

print("\n========== 8 IT FIELDS COUNTS ==========")
print(df["Career_Category"].value_counts().to_string())
print("\nTotal Clean Rows:", len(df))

df.to_csv(OUTPUT_PATH, index=False)
print("Saved cleaned dataset to:", OUTPUT_PATH)