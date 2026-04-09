from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.scoring.graph import scoring_graph

router = APIRouter(prefix="/api/scoring", tags=["scoring"])


class ScoringRequest(BaseModel):
    request_id: str
    question: dict
    rubric: dict
    student_answer: dict


class CriterionScoreResponse(BaseModel):
    criterion_id: str
    score: float
    max_score: float
    rationale: str
    matched_keywords: list[str]
    missing_points: list[str]
    confidence: float    # 항목별 신뢰도 (0.0 ~ 1.0)
    parse_method: str    # json | regex | error


class ScoringResponse(BaseModel):
    request_id: str
    student_id: str
    question_id: str
    total_score: float
    max_score: float
    score_summary: str
    criterion_scores: list[CriterionScoreResponse]
    feedback: str
    overall_confidence: float  # 전체 신뢰도 (0.0 ~ 1.0)
    confidence_level: str      # HIGH | MEDIUM | LOW
    confidence_summary: str    # 신뢰도 요약 메시지
    answer_language: str
    status: str
    scored_at: str


@router.post("/essay", response_model=ScoringResponse)
async def score_essay(request: ScoringRequest):
    initial_state = {
        "request_id": request.request_id,
        "question": request.question,
        "rubric": request.rubric,
        "student_answer": request.student_answer,
        "preprocessed_answer": "",
        "answer_language": "ko",
        "parsed_criteria": [],
        "criterion_scores": [],
        "total_score": 0.0,
        "score_summary": "",
        "feedback": "",
        "formatted_result": None,
        "overall_confidence": 0.0,
        "confidence_level": "LOW",
        "confidence_summary": "",
        "error": None,
        "retry_count": 0,
    }

    try:
        result = await scoring_graph.ainvoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"채점 처리 오류: {str(e)}")

    formatted = result.get("formatted_result")
    if not formatted:
        raise HTTPException(status_code=500, detail="채점 결과 포맷팅 실패")

    return ScoringResponse(**formatted)
