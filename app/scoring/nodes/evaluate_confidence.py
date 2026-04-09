"""
QWK(Quadratic Weighted Kappa) 기반 채점 신뢰도 평가 노드.

■ 항목별 신뢰도 (CriterionScore.confidence, 0.0 ~ 1.0)
  키워드 매칭 비율로 baseline 점수를 산출하고,
  LLM 점수와의 이차 거리로 신뢰도를 계산한다.

    baseline  = (matched / expected_keywords) * max_score
    confidence = 1 - ((llm_score - baseline) / max_score)²

  → LLM 점수와 keyword baseline이 일치할수록 1.0에 가까워진다.

■ 전체 신뢰도 (overall_confidence, -1.0 ~ 1.0)
  모든 항목의 LLM 점수 / baseline 점수를 공통 척도(0~10 정수)로
  정규화한 뒤 QWK를 계산한다.

    QWK = 1 - (Σ w_ij * O_ij) / (Σ w_ij * E_ij)
    w_ij = (i - j)² / (N - 1)²   (이차 가중치)

■ 신뢰도 레벨 (Landis & Koch 기준)
    HIGH   : QWK ≥ 0.80  (almost perfect agreement)
    MEDIUM : QWK ≥ 0.60  (substantial agreement)
    LOW    : QWK <  0.60  (moderate 이하)
"""

from app.scoring.state import ScoringState, CriterionScore

# 정규화 공통 척도 (0 ~ SCALE 정수)
_NORM_SCALE = 10

# 신뢰도 레벨 임계값 (Landis & Koch)
_LEVEL_HIGH   = 0.80
_LEVEL_MEDIUM = 0.60


# ── 내부 유틸리티 ────────────────────────────────────────────────────────────

def _keyword_baseline_score(max_score: float, keywords: list[str], matched: list[str]) -> float:
    """
    루브릭 키워드 매칭 비율로 기준 점수를 산출한다.
    기대 키워드가 없으면 max_score의 50%를 중립값으로 사용한다.
    """
    if not keywords:
        return max_score * 0.5
    ratio = min(len(matched) / len(keywords), 1.0)
    return round(ratio * max_score, 4)


def _normalize_to_int(score: float, max_score: float, scale: int = _NORM_SCALE) -> int:
    """점수를 0 ~ scale 정수로 변환한다."""
    if max_score <= 0:
        return 0
    return round(min(score / max_score, 1.0) * scale)


def _compute_qwk(ratings1: list[int], ratings2: list[int], max_rating: int = _NORM_SCALE) -> float:
    """
    QWK(Quadratic Weighted Kappa) 계산.

    Args:
        ratings1: LLM 채점 점수 (0 ~ max_rating 정수)
        ratings2: 키워드 baseline 점수 (0 ~ max_rating 정수)
        max_rating: 최대 등급 (기본값 10)

    Returns:
        QWK 값 (-1.0 ~ 1.0). 완전 일치 시 1.0, 무작위 수준 시 0.0.
    """
    n = max_rating + 1  # 등급 수 (0 ~ max_rating)
    total = len(ratings1)

    if total == 0:
        return 0.0

    # ① 이차 가중치 행렬: w_ij = (i-j)² / (max_rating)²
    weights = [
        [(i - j) ** 2 / (max_rating ** 2) for j in range(n)]
        for i in range(n)
    ]

    # ② 관측 빈도 행렬 O (정규화)
    O = [[0.0] * n for _ in range(n)]
    for r1, r2 in zip(ratings1, ratings2):
        r1 = max(0, min(r1, max_rating))
        r2 = max(0, min(r2, max_rating))
        O[r1][r2] += 1.0 / total

    # ③ 주변 분포 → 기대 빈도 행렬 E (독립 가정)
    hist1 = [sum(O[i][j] for j in range(n)) for i in range(n)]
    hist2 = [sum(O[i][j] for i in range(n)) for j in range(n)]
    E = [[hist1[i] * hist2[j] for j in range(n)] for i in range(n)]

    # ④ QWK = 1 - (Σ w*O) / (Σ w*E)
    num   = sum(weights[i][j] * O[i][j] for i in range(n) for j in range(n))
    denom = sum(weights[i][j] * E[i][j] for i in range(n) for j in range(n))

    if denom == 0:
        return 1.0  # 모든 점수가 동일 → 완전 일치

    kappa = 1.0 - num / denom
    return round(max(-1.0, min(1.0, kappa)), 4)


def _per_criterion_confidence(llm_score: float, baseline_score: float, max_score: float) -> float:
    """
    단일 항목에 대한 QWK 기반 신뢰도.
    LLM 점수와 baseline 점수 간 이차 거리를 신뢰도로 변환한다.

        confidence = 1 - ((llm_score - baseline_score) / max_score)²

    두 점수가 일치할수록 1.0, 최대로 벌어질수록 0.0에 가까워진다.
    """
    if max_score <= 0:
        return 0.0
    quadratic_diff = ((llm_score - baseline_score) / max_score) ** 2
    return round(max(0.0, min(1.0, 1.0 - quadratic_diff)), 4)


def _confidence_level(qwk: float) -> str:
    """QWK 값을 Landis & Koch 기준으로 레벨 문자열로 변환한다."""
    if qwk >= _LEVEL_HIGH:
        return "HIGH"
    if qwk >= _LEVEL_MEDIUM:
        return "MEDIUM"
    return "LOW"


def _confidence_summary(level: str, qwk: float, low_items: list[str]) -> str:
    qwk_str = f"{qwk:.3f}"
    base = f"채점 신뢰도 {level} (QWK={qwk_str})"
    if not low_items:
        return base + " — 모든 항목이 안정적으로 채점되었습니다."
    items_str = ", ".join(low_items)
    return base + f" — 다음 항목의 신뢰도가 낮습니다: {items_str}"


# ── 노드 ─────────────────────────────────────────────────────────────────────

def evaluate_confidence_node(state: ScoringState) -> ScoringState:
    criterion_scores: list[CriterionScore] = state["criterion_scores"]
    parsed_criteria: list[dict]            = state["parsed_criteria"]

    # 기대 키워드 맵 (criterion_id → keywords)
    keyword_map: dict[str, list[str]] = {
        c["id"]: c.get("keywords", []) for c in parsed_criteria
    }
    # 배점 맵 (criterion_id → max_score, parse_rubric 이후 보정값 우선)
    max_score_map: dict[str, float] = {
        c["id"]: c.get("max_score", 0) for c in parsed_criteria
    }

    llm_ratings:      list[int]           = []
    baseline_ratings: list[int]           = []
    updated_scores:   list[CriterionScore] = []
    low_items:        list[str]            = []

    for cs in criterion_scores:
        expected_kw   = keyword_map.get(cs.criterion_id, [])
        max_s         = max_score_map.get(cs.criterion_id, cs.max_score)

        # baseline 점수 산출
        baseline = _keyword_baseline_score(max_s, expected_kw, cs.matched_keywords)

        # 항목별 신뢰도 (이차 거리)
        conf = _per_criterion_confidence(cs.score, baseline, max_s)

        # 전체 QWK용 정규화 정수 누적
        llm_ratings.append(_normalize_to_int(cs.score, max_s))
        baseline_ratings.append(_normalize_to_int(baseline, max_s))

        updated = CriterionScore(
            criterion_id     = cs.criterion_id,
            score            = cs.score,
            max_score        = cs.max_score,
            rationale        = cs.rationale,
            matched_keywords = cs.matched_keywords,
            missing_points   = cs.missing_points,
            confidence       = conf,
            parse_method     = cs.parse_method,
        )
        updated_scores.append(updated)

        if _confidence_level(conf) == "LOW":
            low_items.append(cs.criterion_id)

    # 전체 QWK 산출
    overall_qwk = _compute_qwk(llm_ratings, baseline_ratings)
    level       = _confidence_level(overall_qwk)
    summary     = _confidence_summary(level, overall_qwk, low_items)

    return {
        **state,
        "criterion_scores":   updated_scores,
        "overall_confidence": overall_qwk,
        "confidence_level":   level,
        "confidence_summary": summary,
    }
