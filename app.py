import io
from pathlib import Path

import docx2txt
import pandas as pd
import pdfplumber
import streamlit as st

from src.resume_ranker import rank_resumes

st.set_page_config(page_title="AI Resume Screening", layout="wide")
st.title("AI Resume Screening and Job-Match Ranking System")
st.write("Rank resumes against a job description using NLP similarity and skill matching.")

job_description = st.text_area(
    "Paste Job Description",
    height=220,
    value="Python machine learning intern with experience in pandas, numpy, scikit-learn, SQL, Streamlit, NLP, and Git."
)

uploaded_files = st.file_uploader(
    "Upload resumes (.txt, .pdf, .docx)",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True,
)


def read_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    data = uploaded_file.read()
    if suffix == ".txt":
        return data.decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        text = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text.append(page.extract_text() or "")
        return "\n".join(text)
    if suffix == ".docx":
        temp_path = Path("temp_resume.docx")
        temp_path.write_bytes(data)
        text = docx2txt.process(str(temp_path))
        temp_path.unlink(missing_ok=True)
        return text
    return ""

if st.button("Rank Resumes"):
    if not job_description.strip():
        st.error("Please paste a job description.")
    elif not uploaded_files:
        st.error("Please upload at least one resume.")
    else:
        resumes = {file.name: read_file(file) for file in uploaded_files}
        results = rank_resumes(job_description, resumes)
        st.subheader("Ranking Results")
        st.dataframe(results, use_container_width=True)
        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button("Download CSV", csv, "resume_ranking.csv", "text/csv")
