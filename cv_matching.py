# cv_matching.py
from typing import Dict, Any, List
import numpy as np
import re

def compute_similarity_scores(
    cv_vector: np.ndarray,
    candidate_vectors: np.ndarray
) -> np.ndarray:
    """
    cv_vector: (dim,) float32, normalized
    candidate_vectors: (k, dim) float32, normalized
    returns sims: (k,) float32 in [0,1]
    """
    sims = np.dot(candidate_vectors, cv_vector)  # cosine if normalized
    sims = np.clip(sims, -1.0, 1.0)
    sims = np.clip(sims, 0.0, 1.0)
    return sims.astype("float32")

def compute_skill_match(
    job_text: str,
    skills: List[str],
) -> Dict[str, Any]:
    """
    Token-based skill matching.
    returns:
      matched_skills: list[str]
      skill_match_percent: float 0..100
    """
    job_text = str(job_text or "").lower()
    job_words = set(re.findall(r"\b\w+\b", job_text))

    matched_skills = []
    for skill in skills:
        s = str(skill).lower().strip()
        if not s:
            continue
        skill_words = set(re.findall(r"\b\w+\b", s))
        if skill_words and (skill_words & job_words):
            matched_skills.append(s)

    if skills:
        skill_match = round(len(matched_skills) / len(skills) * 100, 2)
    else:
        skill_match = 0.0

    # tránh false 100% (giữ logic y như bạn đang làm)
    if skill_match > 95 and len(matched_skills) < len(skills):
        skill_match = 90.0

    return {
        "matched_skills": matched_skills,
        "skill_match_percent": float(skill_match),
    }

def build_final_results(
    top_jobs: List[Dict[str, Any]],
    sims: np.ndarray,
    skills: List[str],  
    alpha: float = 0.7,
    beta: float = 0.3,
    text_col: str = "job_text",
) -> List[Dict[str, Any]]:
    """
    Combine semantic similarity + skill match into final score,
    returns list of result dicts (unsorted).
    """
    final_res = []

    for job, sim in zip(top_jobs, sims):
        job_text = job.get("job_text", job.get(text_col, ""))

        skill_info = compute_skill_match(job_text, skills)
        matched_skills = skill_info["matched_skills"]
        skill_match_percent = skill_info["skill_match_percent"]

        final_score = float(alpha * float(sim) + beta * (skill_match_percent / 100.0))
        final_score = max(0.0, min(final_score, 1.0))

        final_res.append(
            {
                "job_idx": int(job["job_idx"]),
                "job_file": job["job_file"],
                "company": job["company"],
                "similarity": float(round(float(sim), 4)),
                "matched_skills": matched_skills or [],
                "skill_match_percent": float(skill_match_percent),
                "final_score_percent": float(round(final_score * 100.0, 2)),
            }
        )

    return final_res
