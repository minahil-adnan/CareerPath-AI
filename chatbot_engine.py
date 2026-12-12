import re
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "cleaned_career_dataset.csv"
MODEL_NAME_PATH = BASE_DIR / "models" / "best_model_name.txt"
ACCURACY_PATH = BASE_DIR / "models" / "model_accuracy.txt"

PROJECT_FILES = [
    "app.py",
    "preprocessing.py",
    "train_model.py",
    "quiz_questions.py",
    "chatbot_engine.py",
    "inspect_dataset.py"
]


def _get_dataset_stats():
    if not DATA_PATH.exists():
        return (
            "The cleaned dataset (`outputs/cleaned_career_dataset.csv`) has not been generated yet. "
            "Please run `python preprocessing.py` first."
        )
    try:
        df = pd.read_csv(DATA_PATH)
        total_rows = len(df)
        total_cols = len(df.columns)
        counts = df["Career_Category"].value_counts().to_dict() if "Career_Category" in df.columns else {}
        breakdown = ", ".join([f"{k}: {v}" for k, v in counts.items()])
        return (
            f"The cleaned dataset (`outputs/cleaned_career_dataset.csv`) contains **{total_rows} rows** and **{total_cols} columns**. "
            f"Distribution across the 8 IT career fields: {breakdown}."
        )
    except Exception as e:
        return f"An issue occurred while reading the dataset: {e}"


def _get_model_stats():
    model_name = MODEL_NAME_PATH.read_text(encoding="utf-8").strip() if MODEL_NAME_PATH.exists() else "Random Forest"
    acc_str = ""
    if ACCURACY_PATH.exists():
        acc_str = f" with a holdout test accuracy of **{ACCURACY_PATH.read_text(encoding='utf-8').strip()}%**"
    return (
        f"The training script (`train_model.py`) compares three classifiers: **Random Forest**, **Extra Trees**, and **Gradient Boosting**. "
        f"The best-performing selected model is **{model_name}**{acc_str}, saved in `models/best_career_model.pkl`."
    )


def _inspect_code_file(filename):
    fpath = BASE_DIR / filename
    if not fpath.exists():
        return f"File `{filename}` was not found in the project folder."
    content = fpath.read_text(encoding="utf-8", errors="ignore")
    lines = content.splitlines()
    imports = [ln.strip() for ln in lines if ln.strip().startswith(("import ", "from "))][:10]
    defs = [ln.strip() for ln in lines if ln.strip().startswith("def ")][:10]

    summary_map = {
        "app.py": "Main Streamlit web application that powers the Home, Career Assessment, Career Prediction, AI Assistant, and About pages.",
        "preprocessing.py": "Cleans the raw dataset, handles duplicates and missing values, maps roles into 8 IT career fields, and saves `outputs/cleaned_career_dataset.csv`.",
        "train_model.py": "Encodes skill levels from the cleaned dataset, trains Random Forest, Extra Trees, and Gradient Boosting models, and saves the best model to `models/best_career_model.pkl`.",
        "quiz_questions.py": "Stores the 20 assessment questions and their answer choices for the Career Assessment page.",
        "chatbot_engine.py": "Local AI assistant engine that answers questions about your career prediction, the 8 IT fields, dataset statistics, and project files without external paid APIs.",
        "inspect_dataset.py": "Utility script that prints cleaned dataset columns, category counts, and summary statistics in the terminal."
    }

    desc = summary_map.get(filename, f"`{filename}` is a Python script in this project.")
    imp_txt = ", ".join(imports) if imports else "Standard imports"
    def_txt = ", ".join(defs) if defs else "Script-level execution"
    return (
        f"**`{filename}` ({len(lines)} lines):** {desc}\n\n"
        f"- **Main Imports:** `{imp_txt}`\n"
        f"- **Functions:** `{def_txt}`"
    )


def build_knowledge_base(career_info):
    kb = [
        {
            "tags": "dataset rows columns data csv cleaned_career_dataset dataset9000 records",
            "answer": _get_dataset_stats()
        },
        {
            "tags": "model accuracy algorithm random forest extra trees gradient boosting pkl train score",
            "answer": _get_model_stats()
        },
        {
            "tags": "8 fields categories careers list artificial intelligence data science cybersecurity software engineering database administration network engineering business analysis project management",
            "answer": (
                "This system is trained on **8 core IT career fields**:\n"
                "1. Artificial Intelligence\n"
                "2. Data Science\n"
                "3. Cybersecurity\n"
                "4. Software Engineering\n"
                "5. Database Administration\n"
                "6. Network Engineering\n"
                "7. Business Analysis\n"
                "8. Project Management"
            )
        },
        {
            "tags": "libraries packages tools frameworks streamlit pandas scikit learn joblib python",
            "answer": (
                "This project uses the following libraries and tools:\n"
                "- **Python 3:** Core programming language\n"
                "- **Streamlit:** Interactive multi-page web UI and AI chat interface\n"
                "- **Pandas:** Data cleaning, transformation, and DataFrame processing\n"
                "- **Scikit-Learn:** RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, TF-IDF, and Cosine Similarity\n"
                "- **Joblib:** Saving and loading trained models and feature columns"
            )
        }
    ]

    for fname in PROJECT_FILES:
        kb.append({
            "tags": f"file code script {fname} {fname.replace('.py', '')}",
            "answer": _inspect_code_file(fname)
        })

    for field, info in career_info.items():
        kb.append({
            "tags": f"field career {field.lower()} skills roles overview details guidance",
            "answer": (
                f"**{field} — Career Guidance:**\n"
                f"- **Overview:** {info['summary']}\n"
                f"- **Key Skills:** {info['key_skills']}\n"
                f"- **Common Roles:** {info['roles']}"
            )
        })

    return kb


def generate_chat_response(user_query, result_state, career_info):
    q = user_query.strip()
    q_low = q.lower()

    if not q:
        return "Please type a question — you can ask about your prediction, the 8 IT career fields, dataset stats, or any project file."

    if re.fullmatch(r"(hi|hello|hey|greetings|good morning|good afternoon|good evening|salam|assalam o alaikum|aoa|hy)[!. ]*", q_low):
        return (
            "Hello! I am your **CareerPath AI Assistant**. "
            "Ask me anything about your **Career Prediction**, the **8 IT Career Fields**, the **Dataset**, or **Project Files (`app.py`, `train_model.py`, `preprocessing.py`)**!"
        )

    for fname in PROJECT_FILES:
        stem = fname.replace(".py", "")
        if fname in q_low or re.search(rf"\b{re.escape(stem)}\b", q_low):
            return _inspect_code_file(fname)

    prediction_keywords = [
        "my prediction", "my result", "what did i get", "which career",
        "predicted", "recommend", "why", "result", "career", "matched field"
    ]
    if any(k in q_low for k in prediction_keywords) and not any(
        f.lower() in q_low for f in career_info.keys()
    ):
        if not result_state:
            return (
                "You have not submitted the **Career Assessment** yet. "
                "Please complete the 20-question assessment first, and I will explain your recommended IT career field, required skills, and roles."
            )

        rec = result_state.get("career", "Software Engineering")
        algo = result_state.get("model", "Random Forest")
        gpa = result_state.get("gpa", "N/A")
        highlights = result_state.get("highlights", [])
        info = career_info.get(rec, {})

        reason_text = ""
        if highlights:
            reason_text = f"\n- **Selected Assessment Highlights:** {', '.join(highlights[:4])} (CGPA/Score: {gpa})"

        return (
            f"Your recommended IT career field is **{rec}** (Model: **{algo}**).{reason_text}\n\n"
            f"- **Overview:** {info.get('summary', '')}\n"
            f"- **Key Skills:** {info.get('key_skills', '')}\n"
            f"- **Common Roles:** {info.get('roles', '')}"
        )

    for field, info in career_info.items():
        if field.lower() in q_low:
            return (
                f"**{field} — Career Guidance:**\n"
                f"- **Overview:** {info['summary']}\n"
                f"- **Key Skills:** {info['key_skills']}\n"
                f"- **Common Roles:** {info['roles']}"
            )

    kb = build_knowledge_base(career_info)
    corpus = [item["tags"] + " " + item["answer"] for item in kb]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus + [q_low])
    sims = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()

    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])

    if best_score >= 0.08:
        return kb[best_idx]["answer"]

    return (
        "I can help you with your career prediction, IT fields, dataset, and project files. Try asking:\n"
        "- *What is my career prediction and what skills do I need?*\n"
        "- *How many rows are in the dataset?*\n"
        "- *What does `train_model.py` or `preprocessing.py` do?*\n"
        "- *What are the 8 IT career fields?*"
    )