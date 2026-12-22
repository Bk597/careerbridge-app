from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def calculate_match_score(resume_text, job_description):
    documents = [resume_text, job_description]
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(documents)
    
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(score * 100, 2)

def find_missing_skills(resume_text, required_skills_str):
    required_skills = [skill.strip().lower() for skill in required_skills_str.split(',')]
    resume_text_lower = resume_text.lower()
    
    missing_skills = [skill for skill in required_skills if skill not in resume_text_lower]
    return missing_skills