from typing import TypedDict, Optional, List
from dataclasses import dataclass, field


@dataclass
class CriterionScore:
    criterion_id: str
    score: float
    max_score: float
    rationale: str
    matched_keywords: List[str] = field(default_factory=list)
    missing_points: List[str] = field(default_factory=list)
    # 신뢰도
    confidence: float = 0.0           # 0.0 ~ 1.0
    parse_method: str = "unknown"     # json | regex | error


class ScoringState(TypedDict):
    # 입력
    request_id: str
    question: dict
    rubric: dict
    student_answer: dict

    # 전처리 결과
    preprocessed_answer: str
    answer_language: str  # ko / en

    # 루브릭 분해 결과
    parsed_criteria: List[dict]

    # 항목별 채점 결과
    criterion_scores: List[CriterionScore]

    # 종합 판정
    total_score: float
    score_summary: str
    feedback: str

    # 신뢰도 평가
    overall_confidence: float         # 0.0 ~ 1.0
    confidence_level: str             # HIGH | MEDIUM | LOW
    confidence_summary: str           # 사람이 읽을 수 있는 요약

    # 최종 결과 (format_result_node 출력)
    formatted_result: Optional[dict]

    # 메타
    error: Optional[str]
    retry_count: int
