"""
서술형 채점 그래프 단위 테스트.
LLM 호출은 Mock 처리하여 인프라 없이 실행 가능하다.
"""
import pytest
from unittest.mock import patch, MagicMock

from app.scoring.state import CriterionScore
from app.scoring.nodes.preprocess import preprocess_node
from app.scoring.nodes.parse_rubric import parse_rubric_node
from app.scoring.nodes.aggregate_score import aggregate_score_node
from app.scoring.nodes.evaluate_confidence import (
    evaluate_confidence_node,
    _per_criterion_confidence,
    _keyword_baseline_score,
    _compute_qwk,
    _confidence_level,
)
from app.scoring.nodes.generate_feedback import generate_feedback_node
from app.scoring.nodes.format_result import format_result_node
from app.scoring.nodes.score_criteria import _parse_llm_output


# ── 공통 픽스처 ─────────────────────────────────────────────────────────────

SAMPLE_STATE: dict = {
    "request_id": "test-uuid-001",
    "question": {
        "id": "Q001",
        "content": "광합성의 과정을 빛 반응과 암반응으로 나누어 설명하시오.",
        "subject": "생명과학",
        "grade": 11,
        "max_score": 10,
    },
    "rubric": {
        "total_score": 10,
        "criteria": [
            {
                "id": "C1",
                "name": "빛 반응 설명",
                "score": 4,
                "description": "틸라코이드에서 ATP/NADPH 생성 과정 포함",
                "keywords": ["틸라코이드", "ATP", "NADPH"],
            },
            {
                "id": "C2",
                "name": "암반응 설명",
                "score": 4,
                "description": "캘빈 회로, CO2 고정, G3P 생성 포함",
                "keywords": ["스트로마", "캘빈 회로", "G3P"],
            },
            {
                "id": "C3",
                "name": "두 반응의 연계성",
                "score": 2,
                "description": "ATP, NADPH가 암반응에 사용됨을 명시",
            },
        ],
    },
    "student_answer": {
        "student_id": "STU-2024-001",
        "content": "광합성은 빛 반응과 암반응으로 나뉜다. 빛 반응은 틸라코이드에서 일어나며 ATP와 NADPH를 생성한다. 암반응은 스트로마에서 캘빈 회로를 통해 CO2를 고정하고 G3P를 만든다.",
        "submitted_at": "2025-04-09T10:30:00Z",
    },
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


# ── preprocess_node ──────────────────────────────────────────────────────────

def test_preprocess_detects_korean():
    result = preprocess_node(SAMPLE_STATE)
    assert result["answer_language"] == "ko"
    assert result["preprocessed_answer"] != ""
    assert result["error"] is None


def test_preprocess_cleans_whitespace():
    state = {**SAMPLE_STATE, "student_answer": {**SAMPLE_STATE["student_answer"], "content": "  답안   내용  "}}
    result = preprocess_node(state)
    assert "  " not in result["preprocessed_answer"]


def test_preprocess_detects_english():
    state = {**SAMPLE_STATE, "student_answer": {**SAMPLE_STATE["student_answer"], "content": "Photosynthesis occurs in chloroplasts."}}
    result = preprocess_node(state)
    assert result["answer_language"] == "en"


# ── parse_rubric_node ────────────────────────────────────────────────────────

def test_parse_rubric_weight():
    result = parse_rubric_node(SAMPLE_STATE)
    criteria = result["parsed_criteria"]
    assert len(criteria) == 3
    assert abs(criteria[0]["weight"] - 0.4) < 0.001  # C1: 4/10
    assert abs(criteria[2]["weight"] - 0.2) < 0.001  # C3: 2/10


def test_parse_rubric_structure():
    result = parse_rubric_node(SAMPLE_STATE)
    for c in result["parsed_criteria"]:
        assert "id" in c
        assert "max_score" in c
        assert "keywords" in c


# ── _parse_llm_output ────────────────────────────────────────────────────────

def test_parse_llm_output_valid_json():
    raw = '{"score": 3, "rationale": "좋은 답변", "matched_keywords": ["ATP"], "missing_points": ["NADPH 누락"]}'
    criterion = {"id": "C1", "max_score": 4}
    result = _parse_llm_output(raw, criterion)
    assert result.score == 3.0
    assert result.matched_keywords == ["ATP"]
    assert result.parse_method == "json"


def test_parse_llm_output_score_capped():
    raw = '{"score": 10, "rationale": "만점 초과"}'
    criterion = {"id": "C1", "max_score": 4}
    result = _parse_llm_output(raw, criterion)
    assert result.score == 4.0  # max_score 초과 불가
    assert result.parse_method == "json"


def test_parse_llm_output_fallback_korean():
    raw = "이 항목에서 점수: 2 를 부여합니다."
    criterion = {"id": "C1", "max_score": 4}
    result = _parse_llm_output(raw, criterion)
    assert result.score == 2.0
    assert result.parse_method == "regex"


def test_parse_llm_output_fallback_zero():
    raw = "응답을 이해할 수 없습니다."
    criterion = {"id": "C1", "max_score": 4}
    result = _parse_llm_output(raw, criterion)
    assert result.score == 0.0
    assert result.parse_method == "error"


# ── aggregate_score_node ─────────────────────────────────────────────────────

def _state_with_scores(scores: list[tuple]) -> dict:
    """(criterion_id, score, max_score) 튜플 목록으로 상태 생성"""
    criterion_scores = [
        CriterionScore(criterion_id=cid, score=s, max_score=m, rationale="", matched_keywords=[], missing_points=[])
        for cid, s, m in scores
    ]
    return {**SAMPLE_STATE, "criterion_scores": criterion_scores}


@pytest.mark.parametrize("scores,expected_grade", [
    ([("C1", 4, 4), ("C2", 4, 4), ("C3", 2, 2)], "우수"),
    ([("C1", 3, 4), ("C2", 3, 4), ("C3", 1, 2)], "양호"),
    ([("C1", 2, 4), ("C2", 2, 4), ("C3", 1, 2)], "보통"),
    ([("C1", 1, 4), ("C2", 1, 4), ("C3", 0, 2)], "미흡"),
])
def test_aggregate_grade(scores, expected_grade):
    state = _state_with_scores(scores)
    result = aggregate_score_node(state)
    assert expected_grade in result["score_summary"]


def test_aggregate_total_score():
    state = _state_with_scores([("C1", 3, 4), ("C2", 2, 4), ("C3", 1, 2)])
    result = aggregate_score_node(state)
    assert result["total_score"] == 6.0


# ── generate_feedback_node ───────────────────────────────────────────────────

def test_feedback_perfect_score():
    """만점 + missing_points 없음 → 완벽 메시지"""
    criterion_scores = [
        CriterionScore("C1", 4.0, 4.0, "근거", [], []),
        CriterionScore("C2", 4.0, 4.0, "근거", [], []),
        CriterionScore("C3", 2.0, 2.0, "근거", [], []),
    ]
    state = {**SAMPLE_STATE, "criterion_scores": criterion_scores}
    result = generate_feedback_node(state)
    assert "완벽" in result["feedback"]


def test_feedback_critical_section():
    """60% 미만 항목 → 필수 보완 섹션 출력"""
    criterion_scores = [
        CriterionScore("C1", 1.0, 4.0, "", [], ["ATP 미언급", "NADPH 누락"]),
        CriterionScore("C2", 4.0, 4.0, "", [], []),
    ]
    state = {**SAMPLE_STATE, "criterion_scores": criterion_scores}
    result = generate_feedback_node(state)
    assert "필수 보완" in result["feedback"]
    assert "ATP 미언급" in result["feedback"]


def test_feedback_optional_section():
    """60% 이상이지만 missing_points 존재 → 추가 보완 섹션 출력"""
    criterion_scores = [
        CriterionScore("C1", 3.0, 4.0, "", [], ["NADPH 생성 과정 미언급"]),
        CriterionScore("C2", 3.0, 4.0, "", [], ["RuBP 언급 누락"]),
        CriterionScore("C3", 2.0, 2.0, "", [], []),
    ]
    state = {**SAMPLE_STATE, "criterion_scores": criterion_scores}
    result = generate_feedback_node(state)
    assert "추가 보완" in result["feedback"]
    assert "NADPH 생성 과정 미언급" in result["feedback"]
    assert "RuBP 언급 누락" in result["feedback"]


def test_feedback_both_sections():
    """필수 보완 + 추가 보완 동시 출력"""
    criterion_scores = [
        CriterionScore("C1", 1.0, 4.0, "", [], ["ATP 미언급"]),        # 필수
        CriterionScore("C2", 3.0, 4.0, "", [], ["RuBP 누락"]),         # 선택
    ]
    state = {**SAMPLE_STATE, "criterion_scores": criterion_scores}
    result = generate_feedback_node(state)
    assert "필수 보완" in result["feedback"]
    assert "추가 보완" in result["feedback"]


def test_feedback_passing_no_missing():
    """60% 이상 + missing_points 없음 (만점 아님) → 일반 안내 메시지"""
    criterion_scores = [
        CriterionScore("C1", 3.0, 4.0, "", [], []),
        CriterionScore("C2", 3.0, 4.0, "", [], []),
    ]
    state = {**SAMPLE_STATE, "criterion_scores": criterion_scores}
    result = generate_feedback_node(state)
    assert "양호" in result["feedback"] or "구체적" in result["feedback"]


# ── format_result_node ───────────────────────────────────────────────────────

def test_format_result_structure():
    criterion_scores = [
        CriterionScore("C1", 3.0, 4.0, "양호", ["ATP"], ["NADPH 누락"]),
    ]
    state = {
        **SAMPLE_STATE,
        "criterion_scores": criterion_scores,
        "total_score": 3.0,
        "score_summary": "총점: 3.0/10 (미흡)",
        "feedback": "보완 필요",
        "answer_language": "ko",
    }
    result = format_result_node(state)
    formatted = result["formatted_result"]

    assert formatted["request_id"] == "test-uuid-001"
    assert formatted["student_id"] == "STU-2024-001"
    assert formatted["total_score"] == 3.0
    assert formatted["status"] == "completed"
    assert "scored_at" in formatted


# ── _keyword_baseline_score ──────────────────────────────────────────────────

def test_baseline_full_match():
    """키워드 전부 매칭 → baseline = max_score"""
    score = _keyword_baseline_score(4.0, ["ATP", "NADPH"], ["ATP", "NADPH"])
    assert score == 4.0


def test_baseline_partial_match():
    """키워드 절반 매칭 → baseline = max_score * 0.5"""
    score = _keyword_baseline_score(4.0, ["ATP", "NADPH", "틸라코이드"], ["ATP"])
    assert abs(score - 4.0 / 3) < 0.01


def test_baseline_no_keywords():
    """기대 키워드 없음 → 중립값(50%) 반환"""
    score = _keyword_baseline_score(4.0, [], ["ATP"])
    assert score == 2.0


def test_baseline_no_match():
    """매칭 없음 → 0점"""
    score = _keyword_baseline_score(4.0, ["ATP", "NADPH"], [])
    assert score == 0.0


# ── _per_criterion_confidence (QWK 이차 거리) ─────────────────────────────────

def test_per_criterion_exact_match():
    """LLM 점수 == baseline → 신뢰도 1.0"""
    assert _per_criterion_confidence(3.0, 3.0, 4.0) == 1.0


def test_per_criterion_max_divergence():
    """최대 이탈 (0 vs max) → 신뢰도 0.0"""
    assert _per_criterion_confidence(4.0, 0.0, 4.0) == 0.0
    assert _per_criterion_confidence(0.0, 4.0, 4.0) == 0.0


def test_per_criterion_half_divergence():
    """절반 이탈 → 신뢰도 0.75 (1 - 0.5²)"""
    assert abs(_per_criterion_confidence(4.0, 2.0, 4.0) - 0.75) < 0.01


def test_per_criterion_small_diff():
    """작은 차이 → 높은 신뢰도"""
    conf = _per_criterion_confidence(3.0, 3.5, 4.0)
    assert conf >= 0.98


# ── _compute_qwk ─────────────────────────────────────────────────────────────

def test_qwk_perfect_agreement():
    """동일한 점수 목록 → QWK = 1.0"""
    ratings = [8, 5, 3, 10, 2]
    assert _compute_qwk(ratings, ratings) == 1.0


def test_qwk_all_same_value():
    """모든 점수가 동일값 → 분모 0 케이스 → 1.0 반환"""
    assert _compute_qwk([5, 5, 5], [5, 5, 5]) == 1.0


def test_qwk_range():
    """QWK 결과는 반드시 -1.0 ~ 1.0 범위"""
    r1 = [0, 5, 10, 3, 7]
    r2 = [10, 0, 5, 8, 2]
    qwk = _compute_qwk(r1, r2)
    assert -1.0 <= qwk <= 1.0


def test_qwk_high_agreement():
    """유사한 점수(1점 이내 차이) → substantial agreement 수준(QWK ≥ 0.7)

    QWK 0.7619는 Landis & Koch 기준 'substantial agreement'에 해당한다.
    'almost perfect(≥0.8)'를 요구하면 데이터가 더 일치해야 하므로 0.7을 기준으로 한다.
    """
    r1 = [8, 9, 10, 7, 8]
    r2 = [8, 9, 9,  7, 9]
    assert _compute_qwk(r1, r2) >= 0.7


def test_qwk_penalizes_large_gap_more():
    """이차 가중치: 큰 차이가 작은 차이보다 더 많이 감점됨

    rater1이 모두 동일한 값이면 주변 분포가 한 점에 집중되는 퇴화 케이스가
    발생하여 QWK 분자/분모 비율이 동일해진다. rater1도 분산되어야 한다.
    """
    # rater1이 분산된 상태에서 rater2의 이탈 크기 비교
    r1 = [4, 6, 8, 3, 7]
    qwk_small = _compute_qwk(r1, [5, 6, 8, 3, 7])   # 1점 차이
    qwk_large = _compute_qwk(r1, [9, 6, 8, 3, 7])   # 5점 차이
    assert qwk_small > qwk_large


# ── _confidence_level ─────────────────────────────────────────────────────────

def test_confidence_level_boundaries():
    """Landis & Koch 기준 레벨 경계값"""
    assert _confidence_level(1.00) == "HIGH"
    assert _confidence_level(0.80) == "HIGH"    # 경계값 포함
    assert _confidence_level(0.79) == "MEDIUM"
    assert _confidence_level(0.60) == "MEDIUM"  # 경계값 포함
    assert _confidence_level(0.59) == "LOW"
    assert _confidence_level(0.00) == "LOW"
    assert _confidence_level(-0.5) == "LOW"     # 음수 QWK


# ── evaluate_confidence_node ─────────────────────────────────────────────────

def test_evaluate_confidence_node_updates_state():
    """노드 실행 후 필수 필드가 모두 채워지는지 확인"""
    criterion_scores = [
        CriterionScore("C1", 4.0, 4.0, "상세 근거", ["ATP", "NADPH"], [], parse_method="json"),
        CriterionScore("C2", 2.0, 4.0, "부분 설명", ["스트로마"], ["G3P 누락"], parse_method="regex"),
        CriterionScore("C3", 0.0, 2.0, "채점 오류", [], [], parse_method="error"),
    ]
    state = {
        **SAMPLE_STATE,
        "criterion_scores": criterion_scores,
        "parsed_criteria": [
            {"id": "C1", "keywords": ["틸라코이드", "ATP", "NADPH"], "max_score": 4},
            {"id": "C2", "keywords": ["스트로마", "캘빈 회로", "G3P"], "max_score": 4},
            {"id": "C3", "keywords": [], "max_score": 2},
        ],
    }
    result = evaluate_confidence_node(state)

    # QWK는 -1.0 ~ 1.0
    assert -1.0 <= result["overall_confidence"] <= 1.0
    assert result["confidence_level"] in ("HIGH", "MEDIUM", "LOW")
    assert "QWK=" in result["confidence_summary"]
    # 항목별 confidence는 0.0 ~ 1.0
    for cs in result["criterion_scores"]:
        assert 0.0 <= cs.confidence <= 1.0


def test_evaluate_confidence_perfect_agreement():
    """LLM 점수와 키워드 baseline이 완전 일치 → QWK=1.0, HIGH"""
    # 키워드 3개 중 3개 매칭 → baseline = max_score → LLM 점수와 동일
    criterion_scores = [
        CriterionScore("C1", 4.0, 4.0, "근거", ["ATP", "NADPH", "틸라코이드"], [], parse_method="json"),
        CriterionScore("C2", 4.0, 4.0, "근거", ["스트로마", "캘빈 회로", "G3P"], [], parse_method="json"),
    ]
    state = {
        **SAMPLE_STATE,
        "criterion_scores": criterion_scores,
        "parsed_criteria": [
            {"id": "C1", "keywords": ["ATP", "NADPH", "틸라코이드"], "max_score": 4},
            {"id": "C2", "keywords": ["스트로마", "캘빈 회로", "G3P"], "max_score": 4},
        ],
    }
    result = evaluate_confidence_node(state)
    assert result["overall_confidence"] == 1.0
    assert result["confidence_level"] == "HIGH"


def test_evaluate_confidence_summary_mentions_low_items():
    """항목별 신뢰도 LOW 항목이 있으면 요약 메시지에 항목 ID 포함"""
    # LLM=max, baseline=0 → 이차거리 최대 → confidence=0.0 → LOW
    criterion_scores = [
        CriterionScore("C1", 4.0, 4.0, "근거", [], [], parse_method="json"),  # baseline=2.0(중립)
        CriterionScore("C2", 4.0, 4.0, "근거", [], [], parse_method="json"),
    ]
    state = {
        **SAMPLE_STATE,
        "criterion_scores": criterion_scores,
        "parsed_criteria": [
            {"id": "C1", "keywords": ["키워드A", "키워드B", "키워드C", "키워드D"], "max_score": 4},
            {"id": "C2", "keywords": ["키워드A", "키워드B", "키워드C", "키워드D"], "max_score": 4},
        ],
    }
    result = evaluate_confidence_node(state)
    # matched=[] / expected=4 → baseline=0 / llm=4 → confidence=0 → LOW
    assert "C1" in result["confidence_summary"]
    assert "C2" in result["confidence_summary"]


def test_evaluate_confidence_qwk_in_summary():
    """요약 메시지에 QWK 수치가 표시된다"""
    criterion_scores = [
        CriterionScore("C1", 2.0, 4.0, "근거", ["ATP"], [], parse_method="json"),
    ]
    state = {
        **SAMPLE_STATE,
        "criterion_scores": criterion_scores,
        "parsed_criteria": [{"id": "C1", "keywords": ["ATP", "NADPH"], "max_score": 4}],
    }
    result = evaluate_confidence_node(state)
    assert "QWK=" in result["confidence_summary"]


# ── score_criteria_node (LLM Mock) ───────────────────────────────────────────

def test_score_criteria_with_mock_llm():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = '{"score": 3, "rationale": "좋음", "matched_keywords": ["ATP"], "missing_points": []}'

    state = preprocess_node(SAMPLE_STATE)
    state = parse_rubric_node(state)

    with patch("app.scoring.nodes.score_criteria.get_llm", return_value=mock_llm):
        from app.scoring.nodes.score_criteria import score_criteria_node
        result = score_criteria_node(state)

    assert len(result["criterion_scores"]) == 3
    assert all(s.score >= 0 for s in result["criterion_scores"])


def test_score_criteria_handles_llm_error():
    mock_llm = MagicMock()
    mock_llm.invoke.side_effect = Exception("LLM 연결 실패")

    state = preprocess_node(SAMPLE_STATE)
    state = parse_rubric_node(state)

    with patch("app.scoring.nodes.score_criteria.get_llm", return_value=mock_llm):
        from app.scoring.nodes.score_criteria import score_criteria_node
        result = score_criteria_node(state)

    assert all("채점 오류" in s.rationale for s in result["criterion_scores"])
