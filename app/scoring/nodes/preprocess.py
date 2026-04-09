import re
from app.scoring.state import ScoringState


def preprocess_node(state: ScoringState) -> ScoringState:
    raw = state["student_answer"]["content"]

    # 연속 공백 및 특수문자 정제
    cleaned = re.sub(r'\s+', ' ', raw).strip()
    cleaned = re.sub(r'[^\w\s가-힣.,?!;:()\[\]]', '', cleaned)

    # 한국어 비율로 언어 감지
    korean_chars = len(re.findall(r'[가-힣]', cleaned))
    total_chars = len(cleaned.replace(' ', ''))
    lang = "ko" if total_chars > 0 and (korean_chars / total_chars) > 0.3 else "en"

    return {
        **state,
        "preprocessed_answer": cleaned,
        "answer_language": lang,
        "error": None,
    }
