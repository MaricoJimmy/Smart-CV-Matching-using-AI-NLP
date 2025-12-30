# job_ranking.py
from typing import List, Dict, Any

def rank_top_n(final_res: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
    return sorted(final_res, key=lambda x: x["final_score_percent"], reverse=True)[:top_n]
