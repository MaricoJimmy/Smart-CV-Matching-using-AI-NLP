# hr_matching.py
import pdfplumber
import docx
import re
from sentence_transformers import SentenceTransformer, util

#1. Trích xuất text từ CV
def extract_text_from_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text_from_file(path):
    if path.lower().endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif path.lower().endswith(".docx"):
        return extract_text_from_docx(path)
    else:
        raise ValueError("Unsupported file format")

#2. Trích xuất thông tin cơ bản (tên, email, skills, exp)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SKILL_LIST = ["java","spring","spring boot","sql","docker","git","jenkins","agile","scrum","rest api","postgresql","mysql","html","css","javascript"]

def extract_info_from_text(text):
    info = {}
    # email
    emails = EMAIL_RE.findall(text)
    info["email"] = emails[0] if emails else None
    
    # skills
    text_lower = text.lower()
    skills = [s for s in SKILL_LIST if s in text_lower]
    info["skills"] = skills
    
    # experience (năm)
    years_match = re.findall(r"(\d+)\s*năm", text_lower)
    info["experience"] = int(years_match[0]) if years_match else 0
    
    return info

#3. Trích xuất JD
def parse_jd(jd_text):
    jd_lower = jd_text.lower()
    skills_required = [s for s in SKILL_LIST if s in jd_lower]
    exp_match = re.search(r"(\d+)\s*năm", jd_lower)
    exp_required = int(exp_match.group(1)) if exp_match else 0
    return {"skills_required": skills_required, "exp_required": exp_required}

#4. Tính điểm match
def compute_score(cv_info, jd_info):
    skill_score = len(set(cv_info["skills"]) & set(jd_info["skills_required"])) / max(len(jd_info["skills_required"]),1)
    exp_score = 1.0 if cv_info["experience"] >= jd_info["exp_required"] else cv_info["experience"]/max(jd_info["exp_required"],1)
    final_score = 0.7*skill_score + 0.3*exp_score
    return final_score

#5. Semantic similarity nâng cao (tùy chọn)
def semantic_score(cv_text, jd_text, model):
    emb1 = model.encode(cv_text, convert_to_tensor=True)
    emb2 = model.encode(jd_text, convert_to_tensor=True)
    sim = util.pytorch_cos_sim(emb1, emb2).item()
    return sim

#6. Pipeline tổng hợp
def match_candidates(jd_text, cv_files, use_semantic=False):
    model = SentenceTransformer('all-MiniLM-L6-v2') if use_semantic else None
    jd_info = parse_jd(jd_text)
    results = []
    for cv_file in cv_files:
        text = extract_text_from_file(cv_file)
        cv_info = extract_info_from_text(text)
        score = compute_score(cv_info, jd_info)
        if use_semantic:
            score = 0.5*score + 0.5*semantic_score(text, jd_text, model)
        results.append({"file": cv_file, "email": cv_info["email"], "skills": cv_info["skills"], "experience": cv_info["experience"], "score": round(score,2)})
    # sort descending
    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results

#7. Test
if __name__ == "__main__":
    JD = """
    Vị trí: Java Developer
    Yêu cầu: Java, Spring Boot, SQL
    Kinh nghiệm: >= 2 năm
    """
    CV_FILES = ["cv1.pdf", "cv2.docx"]  # thay bằng CV thực tế
    matches = match_candidates(JD, CV_FILES, use_semantic=True)
    for m in matches:
        print(m)
