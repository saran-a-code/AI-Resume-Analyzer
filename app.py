import streamlit as st
import PyPDF2
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Predefined skill list
SKILLS = [
    "Python", "Java", "C++", "JavaScript", "SQL", "HTML", "CSS",
    "Machine Learning", "Deep Learning", "Data Analysis", "Communication",
    "Teamwork", "Leadership", "Problem Solving", "Excel", "Power BI",
    "Django", "Flask", "AWS", "Docker"
]

# -------------------------------
# Functions
# -------------------------------
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text

def extract_skills(text):
    doc = nlp(text)
    found = []
    for token in doc:
        if token.text.lower() in [s.lower() for s in SKILLS]:
            found.append(token.text)
    return list(set(found))

def score_resume(resume_text, jd_text):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(score * 100, 2)

def missing_skills(found_skills, jd_text):
    required = []
    for skill in SKILLS:
        if skill.lower() in jd_text.lower():
            required.append(skill)
    return list(set(required) - set(found_skills))

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🚀 AI Resume Analyzer")

st.markdown("""
Upload your resume (PDF) and a job description (TXT) to analyze skills, calculate a match score, and suggest improvements.
""")

resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
jd_file = st.file_uploader("Upload Job Description (TXT)", type=["txt"])

if resume_file and jd_file:
    # Extract text
    resume_text = extract_text_from_pdf(resume_file)
    jd_text = jd_file.read().decode("utf-8")

    # Extract skills
    skills_found = extract_skills(resume_text)
    match_score = score_resume(resume_text, jd_text)
    missing = missing_skills(skills_found, jd_text)

    # Display results
    st.subheader("✅ Results")
    st.write("**Extracted Skills:**", skills_found)
    st.write("**Resume Match Score:**", f"{match_score}%")
    st.write("**Missing Skills for this Job:**", missing)
