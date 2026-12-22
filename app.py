import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import sys
import subprocess
import urllib.parse
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# ReportLab import for PDF Generation
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# Local Imports Fallback
try:
    from parser import extract_text_from_pdf
    from matcher import calculate_match_score, find_missing_skills
except ImportError:
    def extract_text_from_pdf(pdf_file):
        import pypdf
        reader = pypdf.PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text

    def calculate_match_score(resume_text, job_text):
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf = vectorizer.fit_transform([resume_text, job_text])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return round(sim * 100, 2)

    def find_missing_skills(resume_text, req_skills_str):
        if not req_skills_str:
            return []
        skills = [s.strip().lower() for s in req_skills_str.split(',') if s.strip()]
        missing = [s for s in skills if s not in resume_text.lower()]
        return missing


# ---------------------------------------------------------
# DATASET UPDATER MODULE
# ---------------------------------------------------------
DATASET_CSV = "pakistan_job_market_dataset.csv"

def merge_new_jobs(scraped_records):
    """
    Scraped job records ko existing dataset CSV me merge aur deduplicate karta hai.
    """
    if not scraped_records:
        return 0, "No new records to update."

    new_df = pd.DataFrame(scraped_records)

    if os.path.exists(DATASET_CSV):
        existing_df = pd.read_csv(DATASET_CSV)
        existing_df.columns = [str(col).strip() for col in existing_df.columns]
        
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        
        dedup_cols = ['Job Title', 'Company', 'City']
        valid_cols = [c for c in dedup_cols if c in combined_df.columns]
        
        if valid_cols:
            combined_df.drop_duplicates(subset=valid_cols, keep='last', inplace=True)
    else:
        combined_df = new_df

    combined_df.to_csv(DATASET_CSV, index=False)
    return len(combined_df), "Dataset updated successfully!"


# 1. PAGE CONFIGURATION & CUSTOM STYLING
st.set_page_config(
    page_title="CareerBridge | Advanced AI Job Matcher",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .metric-card {
        background-color: #1e222d;
        border: 1px solid #2d313e;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        margin-bottom: 10px;
    }
    .stApp {
        background-color: #0e1117;
    }
    </style>
""", unsafe_allow_html=True)

st.title("CareerBridge: An AI-Powered Web Application for Job Matching & Career Guidance")
st.caption("An Advanced End-to-End NLP & ML System Trained on Pakistan Job Market Dataset")


# HELPER FUNCTIONS
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def extract_skills_from_resume(resume_text):
    """
    Extracts core technical skills from candidate resume text.
    """
    if not isinstance(resume_text, str):
        return []
    skill_keywords = [
        'python', 'java', 'javascript', 'html', 'css', 'react', 'node', 'laravel', 
        'php', 'sql', 'mysql', 'machine learning', 'data science', 'ai', 'nlp', 
        'flutter', 'android', 'wordpress', 'bootstrap', 'pandas', 'numpy', 'tensorflow', 
        'pytorch', 'scikit-learn', 'deep learning', 'git', 'rest api', 'fastapi', 'flask'
    ]
    found_skills = []
    text_lower = resume_text.lower()
    for skill in skill_keywords:
        if re.search(r'\b' + re.escape(skill) + r'\b', text_lower):
            found_skills.append(skill)
            
    return list(set(found_skills))

def generate_learning_links(skill):
    query = urllib.parse.quote(f"{skill} tutorial for beginners")
    youtube_url = f"https://www.youtube.com/results?search_query={query}"
    coursera_url = f"https://www.coursera.org/search?query={query}"
    roadmap_url = f"https://roadmap.sh/search?q={urllib.parse.quote(skill)}"
    return youtube_url, coursera_url, roadmap_url

def generate_pdf_report(candidate_name, score, top_matches):
    buffer = BytesIO()
    if not REPORTLAB_AVAILABLE:
        buffer.write(b"ReportLab library not installed. Please run: pip install reportlab")
        buffer.seek(0)
        return buffer
        
    p = canvas.Canvas(buffer, pagesize=letter)
    p.setFont("Helvetica-Bold", 16)
    p.drawString(50, 750, "CareerBridge AI Candidate Assessment Report")
    
    p.setFont("Helvetica", 11)
    p.drawString(50, 725, f"Candidate Profile / File: {candidate_name}")
    p.drawString(50, 705, f"Overall Resume Quality Score: {score}/100")
    p.line(50, 695, 550, 695)
    
    p.setFont("Helvetica-Bold", 13)
    p.drawString(50, 670, "Top Matched Job Roles & Recommendations:")
    
    y = 645
    for idx, match in enumerate(top_matches[:5], 1):
        p.setFont("Helvetica-Bold", 10)
        p.drawString(50, y, f"{idx}. {match['Job Title']} at {match['Company']} (Match Score: {match['Match Score (%)']}%)")
        y -= 15
        p.setFont("Helvetica", 9)
        missing = ", ".join(match['Missing Skills List']) if match['Missing Skills List'] else "None (100% Fit)"
        p.drawString(65, y, f"Missing Skills Gap: {missing}")
        y -= 25
        if y < 100:
            p.showPage()
            y = 750
            
    p.showPage()
    p.save()
    buffer.seek(0)
    return buffer


# 2. DATA PREPROCESSING PIPELINE
@st.cache_data
def load_and_preprocess_data():
    csv_path = DATASET_CSV
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        st.error(f"Error: `{csv_path}` not found! Please place dataset file in your project directory.")
        st.stop()

    df.columns = [str(col).strip() for col in df.columns]

    df['Job Title'] = df['Job Title'].fillna('Software Engineer') if 'Job Title' in df.columns else 'Software Engineer'
    df['Company'] = df['Company'].fillna('Unknown Company') if 'Company' in df.columns else 'Unknown Company'
    df['City'] = df['City'].fillna('Pakistan') if 'City' in df.columns else 'Pakistan'
    df['Sector'] = df['Sector'].fillna('IT') if 'Sector' in df.columns else 'IT'
    df['Required Skills'] = df['Required Skills'].fillna('') if 'Required Skills' in df.columns else ''
    df['Experience Required'] = df['Experience Required'].fillna('Fresh Graduate') if 'Experience Required' in df.columns else 'Fresh Graduate'

    df['Cleaned_Skills'] = df['Required Skills'].apply(clean_text)
    df['Combined_Text'] = df['Job Title'] + " " + df['Sector'] + " " + df['Cleaned_Skills']

    return df

jobs_df = load_and_preprocess_data()


# 3. ADVANCED AI DOMAIN CLASSIFIER MODEL
@st.cache_resource
def train_domain_classifier(df):
    X = df['Combined_Text']
    y = df['Job Title']
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=2500, ngram_range=(1, 2))
    X_tfidf = vectorizer.fit_transform(X)
    
    classifier = MultinomialNB(alpha=0.1)
    classifier.fit(X_tfidf, y)
    return vectorizer, classifier

classifier_vec, domain_model = train_domain_classifier(jobs_df)

def evaluate_resume_health(text):
    score = 40
    feedback = []
    
    word_count = len(text.split())
    if word_count > 250:
        score += 25
    elif word_count > 120:
        score += 15
    else:
        feedback.append("Resume content is short. Add comprehensive details regarding your projects, skills, and coursework.")
        
    core_keywords = ['python', 'project', 'education', 'skills', 'experience', 'sql', 'git', 'database', 'development', 'analysis', 'management']
    matched_kw = [kw for kw in core_keywords if kw in text.lower()]
    score += min(35, len(matched_kw) * 3.5)
    
    if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text):
        score += 5
    else:
        feedback.append("Consider clearly highlighting your contact details (Email/LinkedIn).")

    return int(min(100, score)), feedback


# 4. SIDEBAR CONTROLS & DEMO PROFILES
st.sidebar.header("⚙️ Dataset Filters & Controls")
st.sidebar.info(f"📊 Dataset Status: **{len(jobs_df):,}** Job Postings Loaded")

# Live Scraper Trigger Button
st.sidebar.markdown("---")
st.sidebar.subheader("🔄 Live Job Fetcher (2026)")
if st.sidebar.button("🚀 Fetch Latest Jobs Online", key="sidebar_fetch_btn"):
    scraper_script = "ddg_job_scraper.py"
    if not os.path.exists(scraper_script):
        scraper_script = "ddg_job_scraper (1).py"
        
    if os.path.exists(scraper_script):
        with st.spinner("Fetching latest jobs online... Please wait..."):
            try:
                automated_inputs = "10\nPakistan\n2\nn\n"
                res = subprocess.run(
                    [sys.executable, scraper_script],
                    input=automated_inputs,
                    capture_output=True,
                    text=True,
                    timeout=180
                )
                
                excel_files = [f for f in os.listdir('.') if f.endswith('.xlsx')]
                if excel_files:
                    latest_file = max(excel_files, key=os.path.getctime)
                    scraped_df = pd.read_excel(latest_file)
                    records = scraped_df.to_dict('records')
                    count, msg = merge_new_jobs(records)
                    st.cache_data.clear()
                    st.sidebar.success(f"✅ {msg} Total Records: {count}")
                    st.rerun()
                else:
                    st.sidebar.warning("Scraper finished but no Excel output was created.")
            except Exception as e:
                st.sidebar.error(f"Execution Error: {e}")
    else:
        st.sidebar.warning("Scraper script file not found in project directory.")

st.sidebar.markdown("---")
min_match_filter = st.sidebar.slider("Minimum Match Score (%)", 0, 100, 20)
search_job_title = st.sidebar.text_input("🔍 Filter by Job Title", "")

exp_options = jobs_df['Experience Required'].unique().tolist()
exp_filter = st.sidebar.multiselect(
    "Experience Level Filter", 
    options=exp_options,
    default=exp_options
)

st.sidebar.markdown("---")
st.sidebar.subheader("🚀 Quick Evaluation Mode")
sample_cv_choice = st.sidebar.selectbox(
    "Or Choose Pre-Loaded Demo CV:",
    ["Upload Custom PDF", "Sample: Data Scientist & ML Engineer", "Sample: Full Stack Web Developer"]
)


# 5. NAVIGATION TABS
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 CV Matcher & Skill Gap", 
    "📊 Job Market Analytics", 
    "🤖 AI Domain Predictor Pro",
    "💡 Smart Interview & Skill Lab"
])


# TAB 1: ADVANCED CV MATCHING & SKILL GAP
with tab1:
    st.subheader("📄 Candidate Resume Parsing & AI Hybrid Matcher")
    
    cv_text = ""
    candidate_filename = "Uploaded_Resume.pdf"
    
    if sample_cv_choice == "Upload Custom PDF":
        uploaded_cv = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])
        if uploaded_cv is not None:
            cv_text = extract_text_from_pdf(uploaded_cv)
            candidate_filename = uploaded_cv.name
    elif sample_cv_choice == "Sample: Data Scientist & ML Engineer":
        cv_text = "Proficient in Python, Machine Learning, Data Analysis, SQL, TensorFlow, Pandas, NumPy, Deep Learning, and Model Deployment. Experienced in NLP and AI project building."
        candidate_filename = "Demo_Data_Scientist.pdf"
        st.info("💡 Currently analyzing **Pre-Loaded Sample: Data Scientist & ML Engineer**")
    elif sample_cv_choice == "Sample: Full Stack Web Developer":
        cv_text = "Experienced Web Developer skilled in JavaScript, React, Node.js, HTML, CSS, PHP, Laravel, MySQL, REST APIs, Git, and Web Design."
        candidate_filename = "Demo_Web_Developer.pdf"
        st.info("💡 Currently analyzing **Pre-Loaded Sample: Full Stack Web Developer**")

    if cv_text:
        cleaned_cv = clean_text(cv_text)
        resume_score, feedback_list = evaluate_resume_health(cv_text)
        
        st.markdown("### 🔍 Resume Health Checkup")
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.metric("Resume Quality Score", f"{resume_score} / 100")
            st.progress(resume_score / 100)
        with col_b:
            if feedback_list:
                for item in feedback_list:
                    st.info(f"💡 **Optimization Tip:** {item}")
            else:
                st.success("✅ Great work! Your resume covers high-density keywords and structural formatting.")

        # --- ROBUST 2026 LIVE JOB FETCHER BASED ON RESUME SKILLS ---
        extracted_skills = extract_skills_from_resume(cv_text)
        
        st.markdown("---")
        st.subheader("🌐 Dynamic Live Job Fetcher (2026) Based on Resume Skills")
        
        if extracted_skills:
            st.markdown(f"**Detected Skills in Resume:** " + " ".join([f"`{s}`" for s in extracted_skills]))
            
            if st.button("🚀 Fetch 2026 Live Jobs Matching Extracted Skills", key="fetch_2026_live_jobs_btn"):
                query_term = extracted_skills[0]
                with st.spinner(f"Fetching latest 2026 live jobs for '{query_term}' in Pakistan..."):
                    try:
                        scraper_script = "ddg_job_scraper.py"
                        if not os.path.exists(scraper_script):
                            scraper_script = "ddg_job_scraper (1).py"

                        automated_inputs = f"{query_term}\n10\nPakistan\n2\nn\n"
                        
                        res = subprocess.run(
                            [sys.executable, scraper_script],
                            input=automated_inputs,
                            capture_output=True,
                            text=True,
                            timeout=120
                        )
                        
                        excel_files = [f for f in os.listdir('.') if f.endswith('.xlsx')]
                        
                        if excel_files:
                            latest_file = max(excel_files, key=os.path.getctime)
                            scraped_df = pd.read_excel(latest_file)
                            records = scraped_df.to_dict('records')
                            count, msg = merge_new_jobs(records)
                            st.cache_data.clear()
                            st.success(f"✅ Live jobs fetched & merged into CSV! Total records in dataset: {count}")
                            st.rerun()
                        else:
                            st.warning("Scraper ran but didn't generate any .xlsx file. Check terminal logs:")
                            st.code(res.stdout or res.stderr)
                    except Exception as e:
                        st.error(f"Execution Error: {e}")
        else:
            st.info("No technical skills detected in uploaded resume.")
        # -----------------------------------------------------------

        results = []
        for index, row in jobs_df.iterrows():
            if row['Experience Required'] not in exp_filter:
                continue
                
            job_title = row['Job Title']
            company = row['Company']
            location = row['City']
            req_skills = str(row['Required Skills'])
            job_desc = str(row['Combined_Text'])
            
            match_score = calculate_match_score(cleaned_cv, job_desc)
            missing_skills = find_missing_skills(cleaned_cv, req_skills)
            
            all_req = [s.strip() for s in req_skills.split(',') if s.strip()]
            matched_skills = [s for s in all_req if s.lower() not in [m.lower() for m in missing_skills]]

            results.append({
                'Job ID': index + 1,
                'Job Title': job_title,
                'Company': company,
                'Location': location,
                'Experience Level': row['Experience Required'],
                'Match Score (%)': match_score,
                'Required Skills': req_skills,
                'Matched Skills': matched_skills,
                'Missing Skills List': missing_skills,
            })
        
        results_df = pd.DataFrame(results)
        
        if not results_df.empty:
            results_df = results_df[results_df['Match Score (%)'] >= min_match_filter]
            if search_job_title:
                results_df = results_df[results_df['Job Title'].str.contains(search_job_title, case=False)]
            results_df = results_df.sort_values(by='Match Score (%)', ascending=False)

        st.write("---")
        
        top_col1, top_col2 = st.columns([2, 1])
        with top_col1:
            st.subheader(f"🎯 Recommended Job Roles ({len(results_df)} Top Matches)")
        with top_col2:
            if not results_df.empty:
                pdf_bytes = generate_pdf_report(candidate_filename, resume_score, results_df.to_dict('records'))
                st.download_button(
                    label="📄 Download Match Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"CareerBridge_Report_{candidate_filename}.pdf",
                    mime="application/pdf"
                )

        if results_df.empty:
            st.warning("No job roles match your current filter settings. Lower the minimum match score in the sidebar.")
        else:
            top_job = results_df.iloc[0]
            st.markdown(f"#### 🕸 Skill Alignment Radar: `{top_job['Job Title']}`")
            
            req_list = top_job['Matched Skills'] + top_job['Missing Skills List']
            if req_list:
                scores = [100 if s in top_job['Matched Skills'] else 20 for s in req_list]
                
                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=scores,
                    theta=[s.title() for s in req_list],
                    fill='toself',
                    line_color='#00CC96'
                ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    showlegend=False,
                    height=320,
                    margin=dict(l=40, r=40, t=30, b=30)
                )
                st.plotly_chart(fig_radar, use_container_width=True)
               
            for _, row in results_df.head(15).iterrows():
                score = row['Match Score (%)']
                
                with st.expander(f"📌 {row['Job Title']} at {row['Company']} ({row['Location']}) — Match: {score}%"):
                    st.caption(f"**Job ID:** {row['Job ID']} | **Experience:** {row['Experience Level']}")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("**Matched Skills (Already in your CV):**")
                        if row['Matched Skills']:
                            st.write(" ".join([f"`{s}`" for s in row['Matched Skills']]))
                        else:
                            st.caption("No direct skill matches found.")
                    
                    with col2:
                        st.markdown("**Skill Gap (Missing Skills to Acquire):**")
                        if row['Missing Skills List']:
                            st.write(" ".join([f"`❌ {s}`" for s in row['Missing Skills List']]))
                        else:
                            st.success("🎉 Perfect! You possess 100% of the required skills.")

                    if row['Missing Skills List']:
                        st.markdown("#### 🚀 Smart Targeted Learning Roadmap")
                        cols = st.columns(min(len(row['Missing Skills List']), 3) or 1)
                        for idx, s in enumerate(row['Missing Skills List'][:3]):
                            yt, coursera, roadmap = generate_learning_links(s)
                            cols[idx % 3].markdown(f"""
                            **{s.title()}**  
                            [▶️ YouTube]({yt}) | [🎓 Coursera]({coursera}) | [🗺 Roadmap]({roadmap})
                            """)

                    st.markdown("---")
                    btn_col1, btn_col2 = st.columns([1, 1])
                    with btn_col1:
                        search_query = urllib.parse.quote(f"{row['Job Title']} {row['Company']} apply online")
                        apply_url = f"https://www.google.com/search?q={search_query}"
                        st.link_button("🌐 Apply / Search Job Online", apply_url)
                    
                    with btn_col2:
                        with st.popover("📝 In-App Quick Apply"):
                            st.subheader(f"Apply for {row['Job Title']}")
                            st.write(f"**Company:** {row['Company']}")
                            app_name = st.text_input("Candidate Full Name", key=f"name_{row['Job ID']}")
                            app_email = st.text_input("Candidate Email", key=f"email_{row['Job ID']}")
                            if st.button("Submit Application", key=f"btn_{row['Job ID']}"):
                                if app_name and app_email:
                                    st.success(f"🎉 Application submitted for {row['Job Title']} at {row['Company']}!")
                                else:
                                    st.warning("Please fill in both Name and Email.")


# TAB 2: ADVANCED JOB MARKET ANALYTICS
with tab2:
    st.subheader(f"📊 Dynamic Job Market Analytics ({len(jobs_df)} Postings)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🏆 Top 10 High-Demand Job Roles")
        top_jobs = jobs_df['Job Title'].value_counts().head(10).reset_index()
        top_jobs.columns = ['Job Title', 'Openings']
        fig1 = px.bar(
            top_jobs, x='Openings', y='Job Title', orientation='h',
            color='Openings', color_continuous_scale='Viridis',
            title="Most Frequently Posted Job Titles"
        )
        fig1.update_layout(yaxis={'categoryorder':'total ascending'}, showlegend=False)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.markdown("#### 📈 Experience Level Breakdown")
        exp_counts = jobs_df['Experience Required'].value_counts().reset_index()
        exp_counts.columns = ['Experience Required', 'Count']
        fig2 = px.pie(
            exp_counts, values='Count', names='Experience Required',
            hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.write("---")
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("#### 🛠️ Top Most Demanded Skills")
        all_skills_list = [s.strip().title() for sublist in jobs_df['Required Skills'].apply(lambda x: str(x).split(',')) for s in sublist if s.strip()]
        skills_df = pd.DataFrame(pd.Series(all_skills_list).value_counts().head(10)).reset_index()
        skills_df.columns = ['Skill', 'Frequency']
        
        fig3 = px.bar(skills_df, x='Skill', y='Frequency', color='Frequency', color_continuous_scale='Tealgrn')
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("#### 📍 Top Hiring Cities")
        loc_df = jobs_df['City'].value_counts().head(10).reset_index()
        loc_df.columns = ['City', 'Job Count']
        fig4 = px.pie(loc_df, values='Job Count', names='City', color_discrete_sequence=px.colors.qualitative.Set3)
        st.plotly_chart(fig4, use_container_width=True)


# TAB 3: AI DOMAIN PREDICTOR PRO
with tab3:
    st.subheader("🤖 Predict Suitable Job Domain with Confidence Probabilities")
    st.write("Paste candidate summary or bio to get multi-class probabilistic career recommendations trained on dataset.")
    
    user_input = st.text_area("Paste Candidate Bio / Skill Summary / Portfolio Description:", height=130)
    
    if st.button("🚀 Analyze & Predict Domain", key="predict_domain_btn"):
        if user_input.strip():
            cleaned_input = clean_text(user_input)
            vec_input = classifier_vec.transform([cleaned_input])
            
            probabilities = domain_model.predict_proba(vec_input)[0]
            classes = domain_model.classes_
            
            prob_df = pd.DataFrame({
                'Domain': classes,
                'Confidence Probability (%)': probabilities * 100
            }).sort_values(by='Confidence Probability (%)', ascending=False).head(5)
            
            top_domain = prob_df.iloc[0]['Domain']
            top_prob = prob_df.iloc[0]['Confidence Probability (%)']
            
            st.success(f"🎯 **Predicted Best-Fit Domain:** `{top_domain}` ({top_prob:.1f}% Confidence)")
            
            col1, col2 = st.columns([1, 1])
            with col1:
                fig_prob = px.bar(
                    prob_df, x='Confidence Probability (%)', y='Domain', orientation='h',
                    title="Top Predicted Career Paths", color='Confidence Probability (%)',
                    color_continuous_scale='Blues'
                )
                fig_prob.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig_prob, use_container_width=True)
                
            with col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=top_prob,
                    title={'text': f"Confidence: {top_domain}"},
                    gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#00CC96"}}
                ))
                fig_gauge.update_layout(height=300)
                st.plotly_chart(fig_gauge, use_container_width=True)
                
            st.dataframe(prob_df, use_container_width=True)
        else:
            st.warning("Please provide candidate bio text to analyze.")


# TAB 4: SMART INTERVIEW & SKILL LAB
with tab4:
    st.subheader("💡 AI Interview Preparation & Skill Assessment Lab")
    
    selected_role = st.selectbox("Select Role for Preparation:", jobs_df['Job Title'].unique())
    
    st.markdown(f"### 🎯 Top Interview Questions for `{selected_role}`")
    
    q_data = [
        f"1. Explain a core project where you used key technical skills for a {selected_role} role.",
        "2. How do you approach problem-solving and debugging under deadline pressure?",
        "3. Describe a time you collaborated with cross-functional teams.",
        "4. What technical methodologies or frameworks do you follow in your workflow?",
        "5. How do you keep up with recent tech trends in this domain?"
    ]
    
    for q in q_data:
        st.info(q)
        
    st.markdown("---")
    st.markdown("### 📝 Skill Assessment Checklist")
    
    role_skills = jobs_df[jobs_df['Job Title'] == selected_role]['Required Skills'].values
    if len(role_skills) > 0 and str(role_skills[0]) != 'nan':
        skills_arr = [s.strip().title() for s in str(role_skills[0]).split(',') if s.strip()]
        for skill in set(skills_arr):
            st.checkbox(f"I am proficient in {skill}")
    else:
        st.caption("No custom skills listed for this specific title.")