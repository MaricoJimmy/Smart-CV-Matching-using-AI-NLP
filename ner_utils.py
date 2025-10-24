#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
from pathlib import Path
from docx import Document
import pdfplumber
from PIL import Image
import pytesseract


# Danh sách kỹ năng 

SKILL_LIST = [
    "python", "java", "sql", "spring", "spring boot", "docker", "html", "css", "javascript",
    "jquery", "git", "github", "jenkins", "aws", "kubernetes", "machine learning",
    "deep learning", "nlp", "data analysis", "excel", "pytorch", "tensorflow",
    "c++", "c#", "react", "angular", "vue", "nodejs", "rest api", "fastapi", "flask",
    "linux", "unix", "agile", "scrum", "jira", "postgresql", "mongodb"
]

VIETNAMESE_STOPWORDS = [
    "kỹ", "phát", "triển", "trình", "chứng", "chỉ",
    "chuyên", "ngành", "phòng", "ban", "phận", "công", "ty"
]

ADDRESS_KEYWORDS = ["đường", "phố", "quận", "tỉnh", "xã", "phường", "thôn"]
NAME_HINT_KEYWORDS = ["họ tên", "tên", "full name"]

# Tất cả header/section cần loại bỏ trước khi tìm tên
HEADER_BLACKLIST = [
    "mục tiêu", "objective", "profile", "thông tin cá nhân", "career goal",
    "kỹ năng", "skills", "học vấn", "education", "kinh nghiệm", "experience"
]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?84|0)(?:[\s\-\.]?\d){8,11}")
NAME_RE_VI = re.compile(r"\b([A-ZĐÀ-Ỹ][a-zà-ỹđ]+(?:\s+[A-ZĐÀ-Ỹ][a-zà-ỹđ]+){1,4})\b")
YEARS_RE = re.compile(r"(?:(?:hơn|trên|~)?\s*(\d+)\s*năm)")

# Đọc CV

def read_cv(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    text = ""
    if ext == ".pdf":
        with pdfplumber.open(file_path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif ext == ".docx":
        doc = Document(file_path)
        text = "\n".join([p.text for p in doc.paragraphs])
    elif ext in [".jpg", ".jpeg", ".png"]:
        text = pytesseract.image_to_string(Image.open(file_path), lang="vie+eng")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return text


# Chuẩn hóa text

def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"[^\w\s@.+\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def normalize_name(name: str) -> str:
    return " ".join([w.capitalize() for w in name.strip().split()])

#Trích xuất kỹ năng

def extract_skills_with_level(text: str):
    skills_data = {}
    lower = text.lower()
    for s in SKILL_LIST:
        pattern = r"\b" + re.escape(s.lower()).replace("\\ ", r"[\s\-]*") + r"\b"
        if re.search(pattern, lower):
            years_match = YEARS_RE.findall(lower)
            years = int(years_match[0]) if years_match else None
            if years:
                if years >= 3:
                    level = "Expert"
                elif years == 2:
                    level = "Intermediate"
                else:
                    level = "Beginner"
            else:
                if any(k in lower for k in ["thành thạo", "kinh nghiệm sâu", "good knowledge"]):
                    level = "Expert"
                elif any(k in lower for k in ["biết", "hiểu biết", "intermediate"]):
                    level = "Intermediate"
                else:
                    level = "Beginner"
            skills_data[s] = {"level": level, "years": years}
    return skills_data


#  Trích xuất tên

def extract_name_from_text(text: str) -> str:
    lines = text.split("\n")
    # Ưu tiên dòng có "Họ tên" / "Tên"
    for line in lines:
        l = line.lower().strip()
        if any(bl in l for bl in HEADER_BLACKLIST): continue
        if any(ch.isdigit() for ch in line) or "@" in line or "," in line or "." in line: continue
        if any(addr in l for addr in ADDRESS_KEYWORDS): continue
        if any(skill.lower() in l for skill in SKILL_LIST): continue
        if any(k in l for k in NAME_HINT_KEYWORDS):
            name_part = line.split(":")[-1].strip()
            if name_part: return normalize_name(name_part)
    # Backup regex: 2-4 từ viết hoa, không chứa skill / header / dấu
    for line in lines:
        l_lower = line.lower()
        if any(bl in l_lower for bl in HEADER_BLACKLIST): continue
        words = line.strip().split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words):
            if any(skill.lower() in line.lower() for skill in SKILL_LIST): continue
            return normalize_name(line)
    return None

#Trích xuất NER fields

def extract_ner_fields(text: str):
    text_cleaned = clean_text(text)
    name_from_text = extract_name_from_text(text)

    # Backup regex tên
    match_names = NAME_RE_VI.findall(text_cleaned)
    valid_names = [normalize_name(n) for n in match_names if not any(sw in n.lower() for sw in VIETNAMESE_STOPWORDS)]
    names = []
    if name_from_text: names.append(name_from_text)
    for vn in valid_names:
        if vn not in names: names.append(vn)

    emails = EMAIL_RE.findall(text_cleaned)
    phones_raw = PHONE_RE.findall(text_cleaned.replace(" ", ""))
    phones = [p.strip() for p in phones_raw if len(re.sub(r"\D", "", p)) >= 9]

    skills = extract_skills_with_level(text_cleaned)

    return {
        "name": names[0] if names else None,
        "email": emails[0] if emails else None,
        "phone": phones[0] if phones else None,
        "skills": skills,
        "all_names": names,
        "all_emails": emails,
        "all_phones": phones
    }
#Test nhanh
if __name__ == "__main__":
    cv_file = "CVthuctap.pdf"  # Thay bằng file CV của bạn
    text = read_cv(cv_file)
    result = extract_ner_fields(text)
    from pprint import pprint
    pprint(result)
