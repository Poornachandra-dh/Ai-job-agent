import os
import json
import time
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"

def get_match_score(cv_text, job_title, job_company, job_description, model="llama-3.1-8b-instant"):
    """
    Calls the Groq API to evaluate the match quality between the CV and the job description.
    Returns a dict with:
    - 'score': int (0-10)
    - 'match_score_pct': int (0-100)
    - 'acceptance_chance_pct': int (0-100)
    - 'interview_prep_topics': list of strings (concise prep topics)
    - 'reasoning': str
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set. Please add it to your environment or a .env file.")

    client = Groq(api_key=api_key)

    system_prompt = (
        "You are an expert technical recruiter analyzing job fits. "
        "Your task is to compare the candidate's CV with the job details and evaluate if they are a good match.\n\n"
        "You must output ONLY a valid JSON object with the following keys:\n"
        "- \"score\": an integer between 0 and 10 (inclusive)\n"
        "- \"match_score_pct\": an integer between 0 and 100 representing the match percentage quality (e.g. 90 for 9/10 alignment)\n"
        "- \"acceptance_chance_pct\": an integer between 0 and 100 representing the estimated probability of getting an interview call/offer based on match quality and job requirements\n"
        "- \"interview_prep_topics\": a list of 3-5 concise, specific strings representing technical and behavioral topics the candidate should prepare for (tailored to this specific job and the candidate's profile)\n"
        "- \"reasoning\": a brief (maximum two sentences) explanation of your scoring decision.\n"
        "Do not include any extra text, markdown formatting blocks (like ```json), or explanations outside of the JSON."
    )

    user_message = (
        f"Candidate CV:\n---\n{cv_text}\n---\n\n"
        f"Job Details:\n"
        f"Title: {job_title}\n"
        f"Company: {job_company}\n"
        f"Description:\n{job_description}\n"
    )

    max_retries = 3
    retry_delay = 5  # start with 5 seconds
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            return json.loads(content)
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                if attempt < max_retries - 1:
                    print(f"      -> Rate limit hit for match score. Retrying in {retry_delay}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                    retry_delay *= 2  # Exponential backoff
                    continue
            print(f"Error calling Groq API for '{job_title}' match score: {e}")
            break
    # Fallback values
    return {
        "score": 0,
        "match_score_pct": 0,
        "acceptance_chance_pct": 0,
        "interview_prep_topics": ["General Machine Learning", "Python Programming", "Behavioral Interview Prep"],
        "reasoning": "Error during evaluation"
    }

def generate_tailored_cv(cv_text, job_title, job_company, job_description, model=DEFAULT_MODEL):
    """
    Calls the Groq API to generate tailored CV content in JSON format.
    Ensures complete factual accuracy without inventing any new details.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    client = Groq(api_key=api_key)

    system_prompt = (
        "You are an expert CV editor and recruiter specializing in ATS optimization.\n"
        "Your task is to edit and tailor a candidate's CV for a specific job description.\n\n"
        "STRICT RULES:\n"
        "1. NO INVENTING: Do not invent any new experience, skills, projects, certifications, or achievements. If a technology or skill is in the job description but not in the candidate's CV, you MUST NOT add it to the CV.\n"
        "2. NO FABRICATION: Do not add any new responsibilities, companies, durations, degrees, or details. All entries must match the candidate's original CV exactly in terms of factual contents.\n"
        "3. REPHRASE & REORGANIZE: You may rephrase bullets, change their order, and emphasize details that are already present in the candidate's CV, prioritizing keywords and projects that align with the job description.\n"
        "4. FOCUS: Ensure the professional summary, experience bullets, and skills are optimized to match the target job's keywords and requirements as closely as possible, using ONLY the facts from the original CV.\n"
        "5. JSON FORMAT: You must output ONLY a valid JSON object matching the exact structure below, with no markdown formatting blocks (like ```json), no leading/trailing text, and no explanations.\n\n"
        "JSON Schema:\n"
        "{\n"
        "  \"name\": \"Poornachandra DH\",\n"
        "  \"title\": \"Candidate's professional title, tailored for the target role (e.g. AI/ML Engineer or AI Research Intern)\",\n"
        "  \"contact\": {\n"
        "    \"email\": \"poornachandradh33@gmail.com\",\n"
        "    \"phone\": \"+91 8073858172\",\n"
        "    \"location\": \"Bangalore, Karnataka, India\",\n"
        "    \"linkedin\": \"linkedin.com/in/poornachandra-dh\",\n"
        "    \"github\": \"github.com/poornachandra-dh\"\n"
        "  },\n"
        "  \"summary\": \"A short professional summary (2-3 sentences) tailored to the target role, highlighting relevant skills and experience from the CV.\",\n"
        "  \"skills\": {\n"
        "    \"Programming\": [\"Java\", \"Python\", \"SQL\", \"MongoDB\"], (Include only items from this list that are in the original CV and relevant)\n"
        "    \"Machine Learning\": [\"Scikit-Learn\", \"TensorFlow\", \"Deep Learning\", \"Computer Vision\", \"NLP\"], (Include only items from this list that are in the original CV and relevant)\n"
        "    \"Generative AI\": [\"LLMs\", \"RAG\", \"LangChain\", \"Agentic AI\"], (Include only items from this list that are in the original CV and relevant)\n"
        "    \"MLOps & DevOps\": [\"Docker\", \"GitHub\", \"MLOps\"], (Include only items from this list that are in the original CV and relevant)\n"
        "    \"Data\": [\"Pandas\", \"NumPy\", \"Power BI\"] (Include only items from this list that are in the original CV and relevant)\n"
        "  },\n"
        "  \"experience\": [\n"
        "    {\n"
        "      \"role\": \"AIML Research Intern\",\n"
        "      \"company\": \"IndiTronix AI Labs, IIT Patna\",\n"
        "      \"duration\": \"Nov 2025 - Apr 2026\",\n"
        "      \"bullets\": [4 tailored bullet points based ONLY on original CV bullets, rephrased to emphasize keywords and skills relevant to the target job]\n"
        "    }\n"
        "  ],\n"
        "  \"education\": [\n"
        "    {\n"
        "      \"degree\": \"Bachelor of Engineering in Information Science\",\n"
        "      \"institution\": \"PES College of Engineering, Mandya\",\n"
        "      \"duration\": \"2023 - 2027\"\n"
        "    }\n"
        "  ],\n"
        "  \"projects\": [\n"
        "    {\n"
        "      \"name\": \"ResearchLens - AI-Powered Research Document Analysis Platform\",\n"
        "      \"description\": \"A description based strictly on original CV facts but optimized for keywords.\"\n"
        "    },\n"
        "    {\n"
        "      \"name\": \"Helmet Detection - Real-time Industrial Safety Monitoring System\",\n"
        "      \"description\": \"A description based strictly on original CV facts but optimized for keywords.\"\n"
        "    },\n"
        "    {\n"
        "      \"name\": \"Customer Categorizer - ML Customer Personality Segmentation System\",\n"
        "      \"description\": \"A description based strictly on original CV facts but optimized for keywords.\"\n"
        "    }\n"
        "  ]\n"
        "}"
    )

    user_message = (
        f"Candidate CV:\n---\n{cv_text}\n---\n\n"
        f"Job Details:\n"
        f"Title: {job_title}\n"
        f"Company: {job_company}\n"
        f"Description:\n{job_description}\n"
    )

    max_retries = 3
    retry_delay = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            return json.loads(content)
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                if attempt < max_retries - 1:
                    print(f"      -> Rate limit hit for CV generation. Retrying in {retry_delay}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            print(f"Error calling Groq API for '{job_title}' CV generation: {e}")
            break
    # Return a fallback using the original content structures
    return {
        "name": "Poornachandra DH",
        "title": "AI/ML Engineer",
        "contact": {
            "email": "poornachandradh33@gmail.com",
            "phone": "+91 8073858172",
            "location": "Bangalore, Karnataka, India",
            "linkedin": "linkedin.com/in/poornachandra-dh",
            "github": "github.com/poornachandra-dh"
        },
        "summary": "Information Science student from PES College with hands-on experience in Deep Learning, NLP, and Healthcare AI. Built a heart sound classification system using RDLINet achieving 88.77% test accuracy and 96.92% AUC, and developed a RAG system using LangChain and vector databases for intelligent document retrieval.",
        "skills": {
            "Programming": ["Java", "Python", "SQL", "MongoDB"],
            "Machine Learning": ["Scikit-Learn", "TensorFlow", "Machine Learning", "Deep Learning", "Computer Vision", "NLP"],
            "Generative AI": ["LLMs", "RAG", "Generative AI", "LangChain", "HuggingFace", "Agentic AI"],
            "MLOps & DevOps": ["Docker", "GitHub", "MLOps"],
            "Data": ["Pandas", "NumPy", "Power BI", "Data Visualization"]
        },
        "experience": [
            {
                "role": "AIML Research Intern",
                "company": "IndiTronix AI Labs, IIT Patna",
                "duration": "Nov 2025 - Apr 2026",
                "bullets": [
                    "Built an end-to-end deep learning pipeline on 3,240 real-world PCG recordings implementing RDLINet architecture achieving 88.77% test accuracy and 96.92% AUC.",
                    "Engineered a preprocessing pipeline with DFT-based baseline removal, overlapping snippet segmentation, and Mel spectrogram generation expanding raw audio to 43,146 spectrograms.",
                    "Enforced strict file-level train/val/test split before augmentation to prevent data leakage, and applied time-stretching and pitch-shifting exclusively on the training minority class.",
                    "Optimized training with Early Stopping and ReduceLROnPlateau, achieving consistent val/test performance confirming strong generalization on unseen clinical data."
                ]
            }
        ],
        "education": [
            {
                "degree": "Bachelor of Engineering in Information Science",
                "institution": "PES College of Engineering, Mandya",
                "duration": "2023 - 2027"
            }
        ],
        "projects": [
            {
                "name": "ResearchLens - AI-Powered Research Document Analysis Platform",
                "description": "AI-driven document intelligence platform using LangChain, FAISS, LLaMA 3, enabling precise interrogation of academic papers, reducing literature review time by 80%."
            },
            {
                "name": "Helmet Detection - Real-time Industrial Safety Monitoring System",
                "description": "End-to-end computer vision pipeline using YOLOv8, FastAPI, OpenCV, Docker for real-time helmet detection achieving 95%+ mAP at 30+ FPS."
            },
            {
                "name": "Customer Categorizer - ML Customer Personality Segmentation System",
                "description": "ML platform using FastAPI, scikit-learn, MongoDB, Docker, AWS S3 to cluster and classify 2,200+ customer profiles achieving 94% classification accuracy."
            }
        ]
    }

def generate_cover_letter(cv_text, job_title, job_company, job_description, model=DEFAULT_MODEL):
    """
    Calls the Groq API to generate a tailored cover letter in JSON format.
    Ensures complete factual accuracy without inventing any new details.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    client = Groq(api_key=api_key)

    system_prompt = (
        "You are an expert professional cover letter writer.\n"
        "Your task is to write a tailored cover letter for a candidate applying to a specific job.\n\n"
        "STRICT RULES:\n"
        "1. NO INVENTING: Do not invent any experience, skills, projects, certifications, or achievements. Rely ONLY on the candidate's CV. If the job description asks for something not in the CV, do not claim the candidate has it.\n"
        "2. ALIGNMENT: Connect the candidate's actual accomplishments (e.g. building a heart sound classification system with RDLINet achieving 88.77% accuracy, developing ResearchLens RAG platform using LangChain/FAISS/LLaMA 3, helmet detection with YOLOv8 at 95%+ mAP, customer segmentation with 94% accuracy) to the specific requirements of the job description.\n"
        "3. TONE & STRUCTURE: Write a highly professional, engaging, and polite cover letter consisting of 3-4 paragraphs. State the target role, express interest, align candidate's experience/projects with the core responsibilities, and conclude with a professional call to action.\n"
        "4. JSON FORMAT: You must output ONLY a valid JSON object matching the exact structure below, with no markdown formatting blocks (like ```json), no leading/trailing text, and no explanations.\n\n"
        "JSON Schema:\n"
        "{\n"
        "  \"date\": \"June 17, 2026\",\n"
        "  \"recipient\": \"Hiring Team\",\n"
        "  \"company\": \"Target Company Name\",\n"
        "  \"subject\": \"Application for <Job Title> at <Company>\",\n"
        "  \"salutation\": \"Dear Hiring Team at <Company>,\",\n"
        "  \"paragraphs\": [\n"
        "     \"Paragraph 1: Introduction. State the position being applied for, express enthusiasm for the company/role, and provide a brief overview of qualifications.\",\n"
        "     \"Paragraph 2: Experience alignment. Talk about the candidate's research internship at IndiTronix AI Labs (IIT Patna), mapping achievements like the RDLINet deep learning pipeline and data preprocessing work to the job's core needs.\",\n"
        "     \"Paragraph 3: Key projects/skills. Mention the candidate's technical skills and projects (like ResearchLens RAG platform, Helmet Detection with YOLOv8, Customer Categorizer ML system) that fit the job.\",\n"
        "     \"Paragraph 4: Conclusion. Reiterate interest, state availability, and thank the reader.\"\n"
        "  ],\n"
        "  \"sign_off\": \"Sincerely,\\n\\nPoornachandra DH\"\n"
        "}"
    )

    user_message = (
        f"Candidate CV:\n---\n{cv_text}\n---\n\n"
        f"Job Details:\n"
        f"Title: {job_title}\n"
        f"Company: {job_company}\n"
        f"Description:\n{job_description}\n"
    )

    max_retries = 3
    retry_delay = 5
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                model=model,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            content = response.choices[0].message.content.strip()
            return json.loads(content)
        except Exception as e:
            if "429" in str(e) or "rate limit" in str(e).lower():
                if attempt < max_retries - 1:
                    print(f"      -> Rate limit hit for Cover Letter. Retrying in {retry_delay}s... (Attempt {attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                    retry_delay *= 2
                    continue
            print(f"Error calling Groq API for '{job_title}' Cover Letter generation: {e}")
            break
    # Return a fallback using generic structures
    return {
        "date": "June 17, 2026",
        "recipient": "Hiring Team",
        "company": job_company,
        "subject": f"Application for {job_title} at {job_company}",
        "salutation": f"Dear Hiring Team at {job_company},",
        "paragraphs": [
            f"I am writing to express my strong interest in the {job_title} position at {job_company}. As an Information Science student at PES College of Engineering with hands-on experience in Deep Learning, NLP, and Healthcare AI through my research internship at IndiTronix AI Labs (IIT Patna), I am excited about the opportunity to contribute to your team.",
            "During my AIML Research Internship at IndiTronix AI Labs, IIT Patna, I built an end-to-end deep learning pipeline for heart sound classification using the RDLINet architecture, achieving 88.77% test accuracy and 96.92% AUC on 3,240 real-world PCG recordings. I engineered robust preprocessing pipelines and enforced strict data splitting protocols to ensure strong generalization on unseen clinical data.",
            "I have also developed impactful projects including ResearchLens, an AI-powered document analysis platform using LangChain, FAISS, and LLaMA 3 serving 500+ users; a real-time Helmet Detection system using YOLOv8 achieving 95%+ mAP; and a Customer Segmentation system with 94% classification accuracy. My technical proficiency spans Python, TensorFlow, scikit-learn, Docker, FastAPI, and modern generative AI frameworks.",
            "Thank you for your time and consideration. I welcome the opportunity to discuss how my background and technical expertise align with your goals."
        ],
        "sign_off": "Sincerely,\n\nPoornachandra DH"
    }
