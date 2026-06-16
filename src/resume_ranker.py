import re
from dataclasses import dataclass
from typing import Iterable, List, Dict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

COMMON_SKILLS = [
    "python", "java", "c++", "sql", "machine learning", "deep learning",
    "nlp", "pandas", "numpy", "scikit-learn", "tensorflow", "keras",
    "streamlit", "flask", "spring boot", "react", "mysql", "redis",
    "data structures", "algorithms", "rest api", "git", "docker"
]

@dataclass
class ResumeScore:
    filename: str
    similarity_score: float
    skill_score: float
    final_score: float
    matched_skills: str
    missing_skills: str


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_skills(text: str, skills: Iterable[str] = COMMON_SKILLS) -> List[str]:
    cleaned = clean_text(text)
    found = []
    for skill in skills:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, cleaned):
            found.append(skill)
    return sorted(set(found))


def rank_resumes(job_description: str, resumes: Dict[str, str]) -> pd.DataFrame:
    if not resumes:
        return pd.DataFrame()

    names = list(resumes.keys())
    texts = [clean_text(resumes[name]) for name in names]
    job_clean = clean_text(job_description)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([job_clean] + texts)
    similarities = cosine_similarity(matrix[0:1], matrix[1:]).flatten()

    required_skills = set(extract_skills(job_description))
    rows = []

    for name, resume_text, similarity in zip(names, texts, similarities):
        candidate_skills = set(extract_skills(resume_text))
        matched = sorted(required_skills & candidate_skills)
        missing = sorted(required_skills - candidate_skills)
        skill_score = len(matched) / len(required_skills) if required_skills else 0
        final_score = 0.7 * float(similarity) + 0.3 * skill_score
        rows.append(ResumeScore(
            filename=name,
            similarity_score=round(float(similarity) * 100, 2),
            skill_score=round(skill_score * 100, 2),
            final_score=round(final_score * 100, 2),
            matched_skills=", ".join(matched) if matched else "-",
            missing_skills=", ".join(missing) if missing else "-",
        ).__dict__)

    return pd.DataFrame(rows).sort_values("final_score", ascending=False)
