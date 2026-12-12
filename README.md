# CareerPath AI – IT Career Recommendation System

**Smart guidance turns curiosity into a clear career direction.**

## About the Project

CareerPath AI is a machine learning-based IT Career Recommendation System designed to help students identify suitable career paths based on their skills, knowledge, and abilities.

The system analyzes user responses through an interactive assessment and recommends suitable IT career fields. It also provides career information, learning guidance, and an integrated AI Assistant.

## Key Features

- Interactive career assessment.
- Machine learning-based career predictions.
- Recommendations across 8 IT career fields.
- Comparison of multiple ML algorithms.
- Career descriptions and learning roadmaps.
- Integrated AI Assistant.
- Interactive Streamlit interface.

## Supported IT Career Fields

1. Artificial Intelligence
2. Business Analysis
3. Cybersecurity
4. Data Science
5. Database Administration
6. Network Engineering
7. Project Management
8. Software Engineering

## Machine Learning Algorithms

- Random Forest
- Extra Trees
- Gradient Boosting

## Technologies & Libraries

- Python 3.13
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Pickle

## Project Structure

```text
CareerPath-AI/
│
├── app.py
├── train_model.py
├── chatbot_engine.py
├── quiz_questions.py
├── preprocessing.py
│
├── dataset/
│   ├── career_dataset.csv
│   └── dataset9000.csv
│
├── models/
│   ├── best_career_model.pkl
│   ├── random_forest.pkl
│   ├── extra_trees.pkl
│   └── decision_tree.pkl
│
├── outputs/
│   ├── classification_report.txt
│   ├── confusion_matrix.csv
│   └── model_comparison.csv
│
└── requirements.txt
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/minahil-adnan/CareerPath-AI.git
```

### 2. Open the Project Folder

```bash
cd CareerPath-AI
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Application

```bash
python -m streamlit run app.py
```

## Model Performance

The initial evaluation reported 100% accuracy for the three tested algorithms. Further independent validation and data leakage checks are important before treating this result as real-world performance.

## Project Goal

The goal of CareerPath AI is to make IT career exploration easier by connecting students' technical abilities with relevant career opportunities and learning resources.

## Developer

**Minahil Adnan**

BS Artificial Intelligence Student

City University of Science & Information Technology, Peshawar

## License

This project is developed for educational and academic purposes.
