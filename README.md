# AI Resume Screening and Job-Match Ranking System

A Streamlit-based NLP project that ranks resumes against a job description using TF-IDF vectors, cosine similarity, skill matching, and weighted scoring.

## Features
- Upload multiple resumes in `.txt`, `.pdf`, or `.docx` format
- Compare resumes with a target job description
- Generate match percentage and skill-gap analysis
- Download shortlisted candidates as CSV

## Tech Stack
Python, Streamlit, scikit-learn, Pandas, NumPy, PDFPlumber, docx2txt

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Resume Bullet
Built an NLP-based resume screening system that ranks candidate resumes against job descriptions using TF-IDF, cosine similarity, and skill-based scoring.
