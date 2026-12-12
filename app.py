import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from quiz_questions import QUESTIONS

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="CAREERPATH AI",
    page_icon="🎓",
    layout="wide"
)

# ==========================================
# PATHS & CONSTANTS (DO NOT ALTER ML ARTIFACTS)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_career_model.pkl"
MODEL_NAME_PATH = BASE_DIR / "models" / "best_model_name.txt"
FEATURES_PATH = BASE_DIR / "models" / "feature_columns.pkl"

MODEL_ACCURACY = "100.00% (Test set: 1,095 samples)"

PAGES = [
    "Home",
    "Career Assessment",
    "Career Prediction",
    "Career FAQ Guidelines",
    "About"
]

EIGHT_FIELDS = [
    "Artificial Intelligence",
    "Data Science",
    "Cybersecurity",
    "Software Engineering",
    "Database Administration",
    "Network Engineering",
    "Business Analysis",
    "Project Management"
]

CAREER_INFO = {
    "Artificial Intelligence": {
        "summary": "Artificial Intelligence focuses on building smart systems that learn from data, recognize patterns, make predictions, and automate complex tasks.",
        "key_skills": "Python, Machine Learning, Deep Learning, Neural Networks, NLP, Computer Vision",
        "roles": "AI Engineer, Machine Learning Engineer, AI Specialist",
        "why_fit": "It matches interest in smart automation, pattern recognition, machine learning, and building intelligent solutions from data.",
        "why_study": "AI is transforming modern software, data analysis, automation, and problem solving across industries.",
        "benefits": "Strong career growth, practical industry demand, and the ability to build smart data-driven applications."
    },
    "Data Science": {
        "summary": "Data Science focuses on collecting, cleaning, analyzing, and visualizing data to find patterns and support smart decisions.",
        "key_skills": "Python, SQL, Statistics, Data Visualization, Pandas, Scikit-Learn",
        "roles": "Data Scientist, Data Analyst, Analytics Specialist",
        "why_fit": "It matches analytical thinking, working with data and numbers, spotting trends, and making evidence-based decisions.",
        "why_study": "Organizations rely on data analysis to reduce risk, understand trends, and make informed choices.",
        "benefits": "Strong analytical foundation, versatile roles across sectors, and high demand for data insights."
    },
    "Cybersecurity": {
        "summary": "Cybersecurity focuses on protecting computer systems, networks, websites, and sensitive data from cyber attacks and threats.",
        "key_skills": "Network Security, Threat Analysis, Vulnerability Defense, Forensics, Security Monitoring",
        "roles": "Cybersecurity Analyst, Information Security Specialist, SOC Analyst",
        "why_fit": "It matches interest in protecting systems, defending against threats, securing networks, and investigating vulnerabilities.",
        "why_study": "Digital systems and sensitive data need continuous protection, monitoring, and threat defense.",
        "benefits": "Long-term essential demand, hands-on security skills, and high organizational importance."
    },
    "Software Engineering": {
        "summary": "Software Engineering focuses on designing, writing clean code, testing, and building reliable websites, apps, and software systems.",
        "key_skills": "Python, C++, Java, JavaScript, Problem Solving, System Design, Testing",
        "roles": "Software Engineer, Web/App Developer, QA Engineer",
        "why_fit": "It matches interest in coding, building software applications or websites, problem solving, and structured system design.",
        "why_study": "It teaches how to build clean, tested, and maintainable software applications for real users.",
        "benefits": "Broad career opportunities, strong engineering skills, and practical project-building experience."
    },
    "Database Administration": {
        "summary": "Database Administration focuses on organizing, storing, securing, and optimizing databases so data stays safe and fast to access.",
        "key_skills": "SQL, Database Design, Indexing & Query Tuning, Backup & Recovery, Data Security",
        "roles": "Database Administrator (DBA), Database Specialist",
        "why_fit": "It matches structured organization, working with data and SQL, backups, and reliable high-speed data access.",
        "why_study": "Safe storage, fast queries, and reliable backups are essential behind every application.",
        "benefits": "Strong data reliability skills, clear system ownership, and steady enterprise demand."
    },
    "Network Engineering": {
        "summary": "Network Engineering focuses on setting up, connecting, configuring, and troubleshooting computer networks, routers, switches, and servers.",
        "key_skills": "Computer Networking, IP Addressing, Routing & Switching, Troubleshooting, Network Support",
        "roles": "Network Engineer, Infrastructure & Connectivity Specialist",
        "why_fit": "It matches interest in connectivity, routing and switching, infrastructure, and troubleshooting network systems.",
        "why_study": "Networks connect devices, teams, and services so communication stays fast and dependable.",
        "benefits": "Strong infrastructure knowledge, practical troubleshooting skills, and steady technical demand."
    },
    "Business Analysis": {
        "summary": "Business Analysis focuses on understanding user and business needs, planning features, and improving workflows so tech solves real problems.",
        "key_skills": "Requirement Gathering, Workflow Mapping, Analytical Thinking, Communication, Documentation",
        "roles": "Business Analyst, IT Systems Analyst",
        "why_fit": "It matches bridging business goals with technology, understanding user requirements, mapping workflows, and communication.",
        "why_study": "Clear requirements and workflow analysis ensure technical solutions solve real user needs.",
        "benefits": "Strong communication and analytical skills, plus a key role connecting users and technical teams."
    },
    "Project Management": {
        "summary": "Project Management focuses on planning timelines, organizing tasks, guiding teams, and delivering IT projects smoothly and on time.",
        "key_skills": "Task Planning, Agile & Scrum, Team Coordination, Communication, Risk Handling",
        "roles": "IT Project Manager, Project Coordinator, Team Lead",
        "why_fit": "It matches leadership, planning timelines, organizing tasks, coordinating teams, and delivering projects on schedule.",
        "why_study": "Structured planning, task tracking, and coordination keep projects organized and on track.",
        "benefits": "Leadership and planning growth, team coordination skills, and strong value across project teams."
    }
}

ICONS = {
    "cap": '<svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="#F5D0FE" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>',
    "clipboard": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#F5D0FE" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="M12 11h4"/><path d="M12 16h4"/><path d="M8 11h.01"/><path d="M8 16h.01"/></svg>',
    "target": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#F5D0FE" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "chat": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#F5D0FE" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "info": '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#F5D0FE" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
}

HOME_AI_BANNER_SVG = """
<svg viewBox="0 0 1100 185" width="100%" height="180" xmlns="http://www.w3.org/2000/svg" style="border-radius:16px; display:block;">
  <defs>
    <linearGradient id="bannerBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0C0516"/>
      <stop offset="55%" stop-color="#0F083B"/>
      <stop offset="100%" stop-color="#5416B5"/>
    </linearGradient>
    <linearGradient id="accentLine" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#7F3AA1"/>
      <stop offset="100%" stop-color="#F5D0FE"/>
    </linearGradient>
    <filter id="aiGlow" x="-30%" y="-30%" width="160%" height="160%">
      <feGaussianBlur stdDeviation="5" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>
  <rect width="1100" height="185" rx="16" fill="url(#bannerBg)" stroke="#7F3AA1" stroke-width="1.5"/>
  <circle cx="890" cy="92" r="64" fill="#5416B5" opacity="0.38"/>
  <circle cx="945" cy="56" r="32" fill="#7F3AA1" opacity="0.35"/>
  <circle cx="835" cy="132" r="36" fill="#0F083B" opacity="0.5"/>
  <path d="M740 92 H815 L852 54 H928 L965 92 H1030" fill="none" stroke="url(#accentLine)" stroke-width="2.6" opacity="0.95"/>
  <path d="M785 132 H845 L885 92 H945 L985 132" fill="none" stroke="#F5D0FE" stroke-width="2" opacity="0.7"/>
  <circle cx="890" cy="92" r="28" fill="#0C0516" stroke="#F5D0FE" stroke-width="2.6"/>
  <text x="890" y="99" text-anchor="middle" fill="#FFFFFF" font-family="Plus Jakarta Sans, sans-serif" font-size="19" font-weight="800" filter="url(#aiGlow)">AI</text>
  <text x="42" y="76" fill="#F5D0FE" font-family="Plus Jakarta Sans, sans-serif" font-size="14" font-weight="800" letter-spacing="1.4">CAREERPATH AI</text>
  <text x="42" y="116" fill="#FFFFFF" font-family="Plus Jakarta Sans, sans-serif" font-size="26" font-weight="800" filter="url(#aiGlow)">"Smart guidance turns curiosity into a clear career direction."</text>
  <rect x="42" y="138" width="210" height="4" rx="2" fill="url(#accentLine)"/>
</svg>
"""


def build_20_field_questions(field_name, prediction_result=None):
    """Return 20 questions and normal-weight answers tailored to the predicted/selected field."""
    f = field_name if field_name in CAREER_INFO else "Artificial Intelligence"
    info = CAREER_INFO[f]
    gpa_note = ""
    if isinstance(prediction_result, dict) and prediction_result.get("gpa") is not None:
        gpa_note = f" Based on your submitted CGPA ({prediction_result['gpa']}) and quiz answers,"

    return [
        (f"What is {f}?", f"{info['summary']}"),
        (f"Why recommend {f}?", f"We recommend {f} because {info['why_fit'].lower()}"),
        (f"Why study {f}?", f"{info['why_study']}"),
        (f"Benefits of {f}?", f"{info['benefits']}"),
        (f"Why did {f} match my assessment?", f"{gpa_note if gpa_note else 'Based on your assessment inputs,'} your answers aligned closely with {f}. {info['why_fit']}"),
        (f"Key skills in {f}?", f"Key skills in {f} include: {info['key_skills']}."),
        (f"Career roles in {f}?", f"Common roles in {f} include: {info['roles']}."),
        (f"How to start learning {f}?", f"Start with {f} fundamentals, practice {info['key_skills']}, and build small practical projects."),
        (f"Daily tasks in {f}?", f"Daily work involves applying {info['key_skills']} to solve problems related to {f}."),
        (f"Who is {f} best for?", f"{f} is well suited for learners whose interests match this direction: {info['why_fit'].lower()}"),
        (f"First step in {f}?", f"Pick one foundational topic from ({info['key_skills']}) and practice it regularly."),
        (f"Projects to build for {f}?", f"Build 2 to 3 clean projects showing your skills in {info['key_skills']}."),
        (f"Is {f} hard for beginners?", f"Starting with basic concepts and practicing step by step makes {f} much easier to learn."),
        (f"How {f} solves problems?", f"{info['summary']} This is done using skills like {info['key_skills']}."),
        (f"How to prepare for {f} roles?", f"Learn core {f} concepts, practice hands-on tasks, and be ready to explain your projects clearly."),
        (f"Common beginner mistake in {f}?", f"Skipping fundamentals or only reading theory without hands-on practice can slow down progress in {f}."),
        (f"How to practice {f} daily?", f"Spend focused time learning a concept and doing practical exercises with {info['key_skills']}."),
        (f"Portfolio tips for {f}?", f"Keep your {f} projects organized with a clear goal, steps taken, and working output."),
        (f"Next step after {f} suggestion?", f"Explore roles like {info['roles']}, review {info['key_skills']}, and start your first small {f} project."),
        (f"Quick summary of {f}?", f"{info['summary']} Core skills: {info['key_skills']}. Roles: {info['roles']}.")
    ]


# ==========================================
# DARK BACKGROUND (#0C0516 / #0F083B) + #5416B5 & #7F3AA1
# BRIGHT GLOWING HEADINGS + EQUAL BOXES + LEFT-ALIGNED FAQ
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --primary-color: #7F3AA1;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 17px !important;
    font-weight: 400 !important;
    color: #F5F3FF !important;
    accent-color: #7F3AA1 !important;
}

.stApp {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    color: #F5F3FF !important;
}

/* Bright glowing display headings */
h1, h2, h3, h4,
.main-title,
.section-heading,
.eight-fields-banner-title,
.field-only-title,
.career-detail-title,
.step-number,
.step-text,
.result-label,
.result-value,
.card-title,
.faq-q-title,
.faq-list-title {
    font-weight: 800 !important;
}

.header-container {
    text-align: center;
    padding: 16px 0 10px 0;
}

.main-title {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 55%, #C084FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 14px rgba(192, 132, 252, 0.45));
    font-size: 42px !important;
    letter-spacing: 0.4px;
    margin-bottom: 6px;
    flex-wrap: wrap;
}

.title-icon {
    display: inline-flex;
    align-items: center;
    filter: drop-shadow(0 0 10px rgba(245, 208, 254, 0.45));
}

.section-heading {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 75%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 10px rgba(127, 58, 161, 0.45));
    font-size: 27px !important;
    letter-spacing: 0.3px;
    margin-top: 16px;
    margin-bottom: 14px;
}

.eight-fields-banner {
    background: linear-gradient(120deg, #0C0516 0%, #0F083B 65%, #5416B5 100%) !important;
    border: 1.5px solid #7F3AA1 !important;
    border-left: 6px solid #F5D0FE !important;
    border-radius: 14px;
    padding: 15px 20px;
    margin-bottom: 16px;
}

.eight-fields-banner-title {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 80%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 8px rgba(127, 58, 161, 0.4));
    font-size: 23px !important;
    margin: 0;
}

/* Equal-size cards across rows */
.field-only-card,
.step-card,
.uniform-card,
.about-equal-card {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    border: 1.5px solid #5416B5 !important;
    border-top: 4px solid #7F3AA1 !important;
    border-radius: 14px;
    padding: 20px;
    transition: all 0.2s ease;
    margin-bottom: 10px;
}

.field-only-card {
    height: 92px;
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
}

.field-only-card:hover,
.step-card:hover,
.uniform-card:hover,
.about-equal-card:hover {
    border-color: #7F3AA1 !important;
    transform: translateY(-2px);
}

.field-only-title {
    color: #FFFFFF !important;
    font-size: 19px !important;
    font-weight: 700 !important;
    margin: 0;
}

.career-detail-box {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    border: 1.5px solid #5416B5 !important;
    border-left: 6px solid #7F3AA1 !important;
    border-radius: 14px;
    padding: 22px 24px;
    margin: 14px 0 18px 0;
}

.career-detail-title {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 85%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 24px !important;
    margin-bottom: 12px;
}

.career-detail-row {
    color: #F5F3FF !important;
    font-size: 16.5px !important;
    font-weight: 400 !important;
    line-height: 1.6;
    margin-bottom: 8px;
}

.step-card {
    height: 148px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}

.step-number {
    background: linear-gradient(120deg, #0F083B 0%, #5416B5 100%);
    border: 1.5px solid #7F3AA1;
    color: #FFFFFF !important;
    width: 38px;
    height: 38px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 17px !important;
    font-weight: 700 !important;
    margin-bottom: 10px;
}

.step-text {
    font-size: 17px !important;
    font-weight: 700 !important;
    color: #FFFFFF !important;
    line-height: 1.35;
}

.result-card {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    padding: 30px 22px;
    border-radius: 16px;
    border: 1.5px solid #5416B5 !important;
    border-top: 5px solid #7F3AA1 !important;
    text-align: center;
    margin: 16px 0;
}

.result-label {
    color: #F5D0FE !important;
    font-size: 18px !important;
    font-weight: 700 !important;
    letter-spacing: 0.6px;
    margin-bottom: 12px;
}

.result-value {
    color: #FFFFFF !important;
    background: linear-gradient(120deg, #5416B5 0%, #7F3AA1 100%);
    border: 1.5px solid #F5D0FE;
    display: inline-block;
    padding: 10px 22px;
    border-radius: 12px;
    font-size: 30px !important;
    filter: drop-shadow(0 0 12px rgba(127, 58, 161, 0.5));
    margin: 0;
}

.uniform-card {
    height: 245px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    overflow-y: auto;
}

.about-equal-card {
    height: 265px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    overflow-y: auto;
}

.card-title {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 85%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 21px !important;
    margin: 0 0 10px 0;
}

.card-desc {
    font-size: 16.5px !important;
    font-weight: 400 !important;
    color: #F5F3FF !important;
    line-height: 1.65;
    margin: 0;
}

/* FAQ Answer Box (normal text answer, bright bold question heading) */
.faq-answer-box {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    border: 1.5px solid #5416B5 !important;
    border-left: 6px solid #7F3AA1 !important;
    border-radius: 14px;
    padding: 22px 24px;
    min-height: 250px;
}

.faq-q-title {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 85%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 22px !important;
    margin-bottom: 12px;
}

.faq-a-text {
    color: #F5F3FF !important;
    font-size: 17px !important;
    font-weight: 400 !important;
    line-height: 1.7;
}

.faq-list-title {
    background: linear-gradient(120deg, #0F083B 0%, #5416B5 100%) !important;
    border: 1.5px solid #7F3AA1 !important;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 10px;
    color: #FFFFFF !important;
    font-size: 19px !important;
}

/* Text input styling */
div[data-testid="stTextInput"] input {
    background-color: #0C0516 !important;
    color: #F5F3FF !important;
    -webkit-text-fill-color: #F5F3FF !important;
    font-weight: 400 !important;
    caret-color: #7F3AA1 !important;
    border: 1.5px solid #5416B5 !important;
    border-radius: 10px !important;
    padding: 11px 14px !important;
    font-size: 16.5px !important;
    min-height: 46px !important;
}

div[data-testid="stTextInput"] input:focus {
    border-color: #7F3AA1 !important;
}

/* Buttons using #5416B5 & #7F3AA1 */
div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(120deg, #0F083B 0%, #5416B5 100%) !important;
    color: #F5F3FF !important;
    -webkit-text-fill-color: #F5F3FF !important;
    border-radius: 10px !important;
    border: 1.5px solid #7F3AA1 !important;
    padding: 10px 16px !important;
    min-height: 46px !important;
    font-size: 15.5px !important;
    font-weight: 600 !important;
    justify-content: flex-start !important;
    text-align: left !important;
    transition: all 0.2s ease;
}

div.stButton > button > div,
div.stButton > button p,
div.stFormSubmitButton > button > div,
div.stFormSubmitButton > button p {
    justify-content: flex-start !important;
    text-align: left !important;
    width: 100% !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: linear-gradient(120deg, #5416B5 0%, #7F3AA1 100%) !important;
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    border-color: #F5D0FE !important;
}

/* Radio & selection highlights */
div[data-baseweb="radio"] div[role="radio"] {
    border-color: #7F3AA1 !important;
    background-color: #0C0516 !important;
}

div[data-baseweb="radio"] div[aria-checked="true"] {
    border-color: #7F3AA1 !important;
    background-color: #5416B5 !important;
}

div[data-baseweb="radio"] div[aria-checked="true"] > div {
    background-color: #F5F3FF !important;
}

div[role="radiogroup"] label[data-checked="true"],
div[role="radiogroup"] div[aria-checked="true"] + div,
section[data-testid="stSidebar"] [data-baseweb="radio"] div[aria-checked="true"] ~ div {
    color: #F5D0FE !important;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0C0516 0%, #0F083B 100%) !important;
    border-right: 1.5px solid #5416B5 !important;
}

section[data-testid="stSidebar"] * {
    color: #F5F3FF !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p::before,
section[data-testid="stSidebar"] label::before {
    display: none !important;
    content: none !important;
}

h3, h4 {
    background: linear-gradient(120deg, #FFFFFF 0%, #F5D0FE 85%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 22px !important;
}

label p, .stSelectbox label p, .stNumberInput label p, .stRadio label p, .stTextInput label p,
label, .stSelectbox label, .stNumberInput label, .stRadio label, .stTextInput label {
    color: #F5F3FF !important;
    font-size: 16.5px !important;
    font-weight: 400 !important;
}

div[role="radiogroup"] label p,
div[role="radiogroup"] label {
    color: #F5F3FF !important;
    font-size: 16px !important;
    font-weight: 400 !important;
}

div[data-testid="stForm"] {
    background: linear-gradient(145deg, #0C0516 0%, #0F083B 100%) !important;
    padding: 24px;
    border-radius: 14px;
    border: 1.5px solid #5416B5 !important;
}

div[data-testid="stAlert"] {
    background: #0F083B !important;
    color: #F5F3FF !important;
    border: 1.5px solid #7F3AA1 !important;
    border-radius: 12px;
    font-size: 16.5px !important;
    font-weight: 400 !important;
}

@media (max-width: 768px) {
    .main-title {
        font-size: 32px !important;
    }
    .uniform-card,
    .about-equal-card {
        height: auto;
        min-height: 200px;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# HELPER FUNCTIONS
# ==========================================
def trigger_scroll(target_id, nonce):
    st.iframe(
        f"""
        <!DOCTYPE html>
        <html>
        <body>
        <script>
        (function() {{
            const parentWin = window.parent;
            const doc = parentWin.document;
            setTimeout(function() {{
                const el = doc.getElementById("{target_id}");
                if (el) {{
                    el.scrollIntoView({{ behavior: "smooth", block: "start" }});
                }} else {{
                    parentWin.scrollTo({{ top: 0, behavior: "smooth" }});
                }}
            }}, 80);
        }})();
        </script>
        </body>
        </html>
        """,
        width=1,
        height=1,
    )


# ==========================================
# LOAD EXISTING ML MODEL ARTIFACTS (UNTOUCHED)
# ==========================================
@st.cache_resource
def load_resources():
    model = joblib.load(MODEL_PATH)
    feature_cols = joblib.load(FEATURES_PATH)
    if MODEL_NAME_PATH.exists():
        model_name = MODEL_NAME_PATH.read_text(encoding="utf-8").strip()
    else:
        model_name = "Random Forest"
    return model, feature_cols, model_name


try:
    model, feature_cols, model_name = load_resources()
except Exception as error:
    st.error(f"Could not load model files: {error}")
    st.stop()


def render_career_detail_panel(career_name, context_key="home"):
    canonical_name = career_name if career_name in CAREER_INFO else EIGHT_FIELDS[0]
    info = CAREER_INFO[canonical_name]

    st.markdown(
        f"""
        <div id="career-guidance-anchor" class="career-detail-box">
            <div class="career-detail-title">{canonical_name} — Career Guidance</div>
            <div class="career-detail-row">Overview: {info["summary"]}</div>
            <div class="career-detail-row">Why It Fits: {info["why_fit"]}</div>
            <div class="career-detail-row">Key Skills: {info["key_skills"]}</div>
            <div class="career-detail-row">Common Roles: {info["roles"]}</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    if st.button("Hide Details", key=f"hide_{context_key}_{canonical_name}"):
        st.session_state.selected_career = None
        st.session_state.scroll_target = "top-page-anchor"
        st.session_state.scroll_nonce += 1
        st.rerun()


def build_model_input_from_quiz(answers, gpa_val, cols):
    scores = {field: 2.0 for field in EIGHT_FIELDS}

    def boost_field(field_name, pts):
        if field_name in scores:
            scores[field_name] += pts

    all_values = [str(v) for v in answers.values()]
    combined_low = " ".join(all_values).lower()

    typed_interest = str(answers.get(7, "")).lower().strip()
    if typed_interest:
        if any(k in typed_interest for k in ["ai", "artificial intelligence", "machine learning", "ml", "deep learning", "neural", "automation", "model"]):
            boost_field("Artificial Intelligence", 3.5)
        if any(k in typed_interest for k in ["data science", "data analysis", "analytics", "statistics", "pandas", "visualization", "insights", "data"]):
            boost_field("Data Science", 3.5)
        if any(k in typed_interest for k in ["cyber", "security", "hacking", "forensics", "soc", "threat", "defense"]):
            boost_field("Cybersecurity", 3.5)
        if any(k in typed_interest for k in ["software", "web", "app", "coding", "programming", "developer", "development", "full stack"]):
            boost_field("Software Engineering", 3.5)
        if any(k in typed_interest for k in ["database", "dba", "sql", "query", "storage"]):
            boost_field("Database Administration", 3.5)
        if any(k in typed_interest for k in ["network", "networking", "routing", "switching", "tcp", "ip", "server", "infrastructure"]):
            boost_field("Network Engineering", 3.5)
        if any(k in typed_interest for k in ["business analysis", "business", "requirement", "workflow", "process", "stakeholder"]):
            boost_field("Business Analysis", 3.5)
        if any(k in typed_interest for k in ["project management", "project", "agile", "scrum", "management", "planning", "team lead", "coordination"]):
            boost_field("Project Management", 3.5)

    q4 = str(answers.get(3, "")).lower()
    if "ai" in q4:
        boost_field("Artificial Intelligence", 2.0)
    elif "data analysis" in q4:
        boost_field("Data Science", 2.0)
    elif "cybersecurity" in q4:
        boost_field("Cybersecurity", 2.0)
    elif "software" in q4:
        boost_field("Software Engineering", 2.0)
    elif "database" in q4:
        boost_field("Database Administration", 2.0)
    elif "networking" in q4:
        boost_field("Network Engineering", 2.0)
    elif "business" in q4:
        boost_field("Business Analysis", 2.0)
    elif "project" in q4:
        boost_field("Project Management", 2.0)

    q9 = str(answers.get(8, "")).strip()
    if q9 in scores:
        boost_field(q9, 3.0)

    q16 = str(answers.get(15, "")).lower()
    if "ai" in q16 or "automated" in q16:
        boost_field("Artificial Intelligence", 2.0)
    elif "insights" in q16 or "patterns" in q16:
        boost_field("Data Science", 2.0)
    elif "safe and secure" in q16:
        boost_field("Cybersecurity", 2.0)
    elif "software, websites, or apps" in q16:
        boost_field("Software Engineering", 2.0)
    elif "databases" in q16:
        boost_field("Database Administration", 2.0)
    elif "networks" in q16:
        boost_field("Network Engineering", 2.0)
    elif "business workflow" in q16:
        boost_field("Business Analysis", 2.0)
    elif "team project" in q16:
        boost_field("Project Management", 2.0)

    if any(w in combined_low for w in ["sql", "database"]):
        boost_field("Database Administration", 1.0)
    if "python" in combined_low:
        boost_field("Artificial Intelligence", 0.8)
        boost_field("Data Science", 0.8)
        boost_field("Software Engineering", 0.6)

    gpa_boost = 0.8 if float(gpa_val) >= 3.5 else 0.0

    ai_val = min(6.0, scores["Artificial Intelligence"] + gpa_boost)
    ds_val = min(6.0, scores["Data Science"] + gpa_boost)
    sec_val = min(6.0, scores["Cybersecurity"])
    se_val = min(6.0, scores["Software Engineering"] + gpa_boost)
    db_val = min(6.0, scores["Database Administration"])
    net_val = min(6.0, scores["Network Engineering"])
    ba_val = min(6.0, scores["Business Analysis"])
    pm_val = min(6.0, scores["Project Management"])

    feature_scores = {
        "AI ML": ai_val,
        "Data Science": ds_val,
        "Cyber Security": sec_val,
        "Software Engineering": se_val,
        "Programming Skills": max(se_val, ai_val, 3.0),
        "Development": max(se_val, 3.0),
        "Database Fundamentals": max(db_val, ds_val, 3.0),
        "Networking": max(net_val, sec_val, 3.0),
        "Computer Forensics Fundamentals": max(sec_val, 3.0),
        "Computer Architecture": max(se_val, net_val, 3.0),
        "Distributed Computing Systems": max(se_val, ai_val, 3.0),
        "Business Analysis": max(ba_val, ds_val, 3.0),
        "Project Management": max(pm_val, ba_val, 3.0),
        "Troubleshooting skills": max(sec_val, net_val, se_val, 3.0),
        "Technical Communication": max(ba_val, pm_val, 3.0),
        "Communication skills": max(ba_val, pm_val, 3.0),
        "Graphics Designing": 3.0
    }

    row = {col: float(feature_scores.get(col, 3.0)) for col in cols}
    return pd.DataFrame([row])[cols]


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

if "navigation" not in st.session_state:
    st.session_state.navigation = st.session_state.page

if "result" not in st.session_state:
    st.session_state.result = None

if "selected_career" not in st.session_state:
    st.session_state.selected_career = None

if "scroll_target" not in st.session_state:
    st.session_state.scroll_target = None

if "scroll_nonce" not in st.session_state:
    st.session_state.scroll_nonce = 0

if "faq_selected_idx" not in st.session_state:
    st.session_state.faq_selected_idx = 0

if "faq_field_choice" not in st.session_state:
    st.session_state.faq_field_choice = None


def sync_from_sidebar():
    st.session_state.page = st.session_state.navigation
    st.session_state.selected_career = None


def go_to_page(target_page):
    st.session_state.page = target_page
    st.session_state.navigation = target_page
    st.session_state.selected_career = None


def go_to_next_page():
    current_idx = PAGES.index(st.session_state.page)
    next_page = PAGES[(current_idx + 1) % len(PAGES)]
    st.session_state.page = next_page
    st.session_state.navigation = next_page
    st.session_state.selected_career = None


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:10px; padding:12px 0 4px 0;">
        {ICONS["cap"]}
        <span style="font-size:22px; font-weight:800; color:#FFFFFF;">CAREERPATH AI</span>
    </div>
    """,
    unsafe_allow_html=True
)
st.sidebar.markdown("---")

st.sidebar.radio(
    "Navigation",
    PAGES,
    key="navigation",
    on_change=sync_from_sidebar
)

page = st.session_state.page

st.markdown('<div id="top-page-anchor"></div>', unsafe_allow_html=True)

if st.session_state.scroll_target:
    trigger_scroll(st.session_state.scroll_target, st.session_state.scroll_nonce)
    st.session_state.scroll_target = None


# ==========================================
# HOME PAGE
# ==========================================
if page == "Home":
    st.markdown(
        f"""
        <div class="header-container">
            <div class="main-title">
                <span class="title-icon">{ICONS["cap"]}</span>
                <span>CareerPath AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(HOME_AI_BANNER_SVG, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        """
        <div class="eight-fields-banner">
            <div class="eight-fields-banner-title">8 IT Career Fields</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    for row_start in range(0, len(EIGHT_FIELDS), 2):
        cols = st.columns(2)
        for offset in range(2):
            idx = row_start + offset
            if idx < len(EIGHT_FIELDS):
                field_name = EIGHT_FIELDS[idx]
                with cols[offset]:
                    st.markdown(
                        f"""
                        <div class="field-only-card">
                            <h4 class="field-only-title">{idx + 1}. {field_name}</h4>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    if st.button(f"Explore {field_name} →", key=f"btn_field_{idx}", use_container_width=True):
                        st.session_state.selected_career = field_name
                        st.session_state.scroll_target = "career-guidance-anchor"
                        st.session_state.scroll_nonce += 1
                        st.rerun()
                    st.write("")

    if st.session_state.selected_career:
        render_career_detail_panel(st.session_state.selected_career, context_key="home")

    st.markdown("---")
    st.markdown('<div class="section-heading">How It Works</div>', unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown('<div class="step-card"><div class="step-number">1</div><div class="step-text">Career Assessment</div></div>', unsafe_allow_html=True)
    with s2:
        st.markdown('<div class="step-card"><div class="step-number">2</div><div class="step-text">Answer Questions</div></div>', unsafe_allow_html=True)
    with s3:
        st.markdown('<div class="step-card"><div class="step-number">3</div><div class="step-text">ML Prediction</div></div>', unsafe_allow_html=True)
    with s4:
        st.markdown('<div class="step-card"><div class="step-number">4</div><div class="step-text">Career FAQ Guidelines</div></div>', unsafe_allow_html=True)

    st.write("")
    st.button("Next →", key="next_from_home", use_container_width=True, on_click=go_to_next_page)


# ==========================================
# CAREER ASSESSMENT PAGE
# ==========================================
elif page == "Career Assessment":
    st.markdown(
        f"""
        <div class="header-container">
            <div class="main-title">
                <span class="title-icon">{ICONS["clipboard"]}</span>
                <span>Career Assessment</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    answers = {}

    with st.form("career_assessment_form"):
        st.markdown("### Academic & CGPA Details")
        gpa_value = st.number_input(
            "Enter your CGPA (0.0 - 4.0) or GPA / Score:",
            min_value=0.0,
            max_value=100.0,
            value=3.20,
            step=0.1,
            key="user_gpa"
        )

        st.markdown("---")
        for idx, q in enumerate(QUESTIONS):
            if q.get("type") == "text":
                answers[idx] = st.text_input(
                    q["question"],
                    value="",
                    placeholder=q.get("placeholder", "Type your answer here..."),
                    key=f"q_{idx}"
                )
            elif len(q["options"]) <= 3:
                answers[idx] = st.radio(q["question"], q["options"], horizontal=True, key=f"q_{idx}")
            else:
                answers[idx] = st.selectbox(q["question"], q["options"], key=f"q_{idx}")

        st.write("")
        submitted = st.form_submit_button("Submit Career Assessment", use_container_width=True)

    if submitted:
        input_df = build_model_input_from_quiz(answers, gpa_value, feature_cols)
        try:
            prediction = str(model.predict(input_df)[0]).strip()
            if prediction not in EIGHT_FIELDS:
                prediction = EIGHT_FIELDS[0]

            highlights = [str(answers[i]).strip() for i in [1, 3, 5, 7, 8] if i in answers and str(answers[i]).strip()]

            st.session_state.result = {
                "career": prediction,
                "model": model_name,
                "gpa": gpa_value,
                "highlights": highlights
            }
            st.session_state.faq_field_choice = prediction
            st.session_state.faq_selected_idx = 0

            st.success("Assessment submitted successfully!")
            st.button(
                "View Career Prediction →",
                key="view_prediction_after_submit",
                use_container_width=True,
                on_click=go_to_page,
                args=("Career Prediction",)
            )
        except Exception as error:
            st.error(f"Prediction error: {error}")

    st.write("")
    st.button("Next →", key="next_from_assessment", use_container_width=True, on_click=go_to_next_page)


# ==========================================
# CAREER PREDICTION PAGE
# ==========================================
elif page == "Career Prediction":
    st.markdown(
        f"""
        <div class="header-container">
            <div class="main-title">
                <span class="title-icon">{ICONS["target"]}</span>
                <span>Career Prediction</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.result is None:
        st.warning("Please complete the career assessment first.")
    else:
        result = st.session_state.result
        recommended_career = str(result["career"]).strip()
        if recommended_career not in EIGHT_FIELDS:
            recommended_career = EIGHT_FIELDS[0]

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Your Recommended IT Career</div>
                <div class="result-value">{recommended_career}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            if st.button(f"View Details About {recommended_career} →", key="btn_result_details", use_container_width=True):
                st.session_state.selected_career = recommended_career
                st.session_state.scroll_target = "career-guidance-anchor"
                st.session_state.scroll_nonce += 1
                st.rerun()

        with col_d2:
            st.button(
                "Open Career FAQ Guidelines →",
                key="btn_ask_ai_pred",
                use_container_width=True,
                on_click=go_to_page,
                args=("Career FAQ Guidelines",)
            )

        if st.session_state.selected_career:
            render_career_detail_panel(recommended_career, context_key="prediction")

        st.write("")
        st.markdown("### Model Information")
        st.markdown(f'<div style="font-size:17px; font-weight:400; color:#F5F3FF;">Selected Algorithm: {result["model"]}</div>', unsafe_allow_html=True)
        st.write("")

        if st.button("Retake Assessment", key="btn_retake"):
            st.session_state.result = None
            st.session_state.selected_career = None
            st.session_state.faq_field_choice = None
            st.rerun()

    st.write("")
    st.button("Next →", key="next_from_prediction", use_container_width=True, on_click=go_to_next_page)


# ==========================================
# CAREER FAQ GUIDELINES PAGE (20 QUESTIONS + CLICK TO ANSWER)
# ==========================================
elif page == "Career FAQ Guidelines":
    st.markdown(
        f"""
        <div class="header-container">
            <div class="main-title">
                <span class="title-icon">{ICONS["chat"]}</span>
                <span>Career FAQ Guidelines</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.session_state.faq_field_choice in CAREER_INFO:
        active_field = st.session_state.faq_field_choice
    elif isinstance(st.session_state.result, dict) and st.session_state.result.get("career") in CAREER_INFO:
        active_field = str(st.session_state.result["career"]).strip()
    else:
        active_field = "Artificial Intelligence"

    selected_field = st.selectbox(
        "Field:",
        EIGHT_FIELDS,
        index=EIGHT_FIELDS.index(active_field),
        key="faq_field_selector"
    )
    if selected_field != active_field:
        st.session_state.faq_field_choice = selected_field
        st.session_state.faq_selected_idx = 0
        st.rerun()

    qa_20 = build_20_field_questions(selected_field, st.session_state.result)
    q_idx = max(0, min(st.session_state.faq_selected_idx, len(qa_20) - 1))
    current_q, current_a = qa_20[q_idx]

    ans_col, list_col = st.columns([1.45, 1.0], gap="large")

    with ans_col:
        st.markdown(
            f"""
            <div class="faq-answer-box">
                <div class="faq-q-title">{q_idx + 1}. {current_q}</div>
                <div class="faq-a-text">{current_a}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with list_col:
        st.markdown(
            f'<div class="faq-list-title">20 Questions — {selected_field}</div>',
            unsafe_allow_html=True
        )
        for idx, (q_item, _) in enumerate(qa_20):
            if st.button(f"{idx + 1}. {q_item}", key=f"faq20_{selected_field}_{idx}", use_container_width=True):
                st.session_state.faq_selected_idx = idx
                st.rerun()

    st.write("")
    st.button("Next →", key="next_from_faq", use_container_width=True, on_click=go_to_next_page)


# ==========================================
# ABOUT PAGE (EQUAL-SIZE BOXES + DATASET, LIBRARIES & ACCURACY SECTION)
# ==========================================
elif page == "About":
    st.markdown(
        f"""
        <div class="header-container">
            <div class="main-title">
                <span class="title-icon">{ICONS["info"]}</span>
                <span>About CareerPath AI</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    col_lib, col_acc = st.columns(2)

    with col_lib:
        st.markdown(
            """
            <div class="uniform-card">
                <h4 class="card-title">Technologies Used</h4>
                <p class="card-desc">
                    • Python & Streamlit<br>
                    • Pandas & NumPy<br>
                    • Scikit-Learn & Joblib<br>
                    • Career FAQ Guidelines Engine
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_acc:
        st.markdown(
            f"""
            <div class="uniform-card">
                <h4 class="card-title">Model & System Info</h4>
                <p class="card-desc">
                    • ML Model: {model_name}<br>
                    • Career Fields: 8 IT Fields<br>
                    • Guided Questions Per Field: 20<br>
                    • Feature Count: {len(feature_cols)} Features
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")
    col_cat, col_feat = st.columns(2)

    with col_cat:
        st.markdown(
            """
            <div class="uniform-card">
                <h4 class="card-title">8 IT Fields</h4>
                <p class="card-desc">
                    1. Artificial Intelligence<br>
                    2. Data Science<br>
                    3. Cybersecurity<br>
                    4. Software Engineering<br>
                    5. Database Administration<br>
                    6. Network Engineering<br>
                    7. Business Analysis<br>
                    8. Project Management
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_feat:
        st.markdown(
            """
            <div class="uniform-card">
                <h4 class="card-title">Design & Features</h4>
                <p class="card-desc">
                    • Dark UI Gradient & Glowing Headings<br>
                    • 8 IT Fields Exploration & Quiz<br>
                    • Trained ML Career Prediction<br>
                    • 20 Click-to-View Field FAQs
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown('<div class="section-heading">Dataset, Libraries & Model Accuracy</div>', unsafe_allow_html=True)

    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(
            """
            <div class="about-equal-card">
                <h4 class="card-title">Dataset & Structure</h4>
                <p class="card-desc">
                    • 8 IT Career Categories<br>
                    • Structured Skill & Interest Features<br>
                    • Evaluated on 1,095 Test Samples
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with d2:
        st.markdown(
            """
            <div class="about-equal-card">
                <h4 class="card-title">Libraries & Roles</h4>
                <p class="card-desc">
                    • Streamlit: Web UI & Multi-Page App<br>
                    • Pandas & NumPy: DataFrames & Arrays<br>
                    • Scikit-Learn & Joblib: Model & Inference
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    with d3:
        st.markdown(
            f"""
            <div class="about-equal-card">
                <h4 class="card-title">Model Accuracy</h4>
                <p class="card-desc">
                    • Best Model: {model_name}<br>
                    • Test Accuracy: {MODEL_ACCURACY}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.caption("CareerPath AI")

    st.write("")
    st.button("Next →", key="next_from_about", use_container_width=True, on_click=go_to_next_page)