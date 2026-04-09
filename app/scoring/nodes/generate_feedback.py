from app.scoring.state import ScoringState, CriterionScore


def generate_feedback_node(state: ScoringState) -> ScoringState:
    scores = state["criterion_scores"]

    # 완전 만점 + missing_points 전혀 없음 → 완벽한 답안
    is_perfect = all(s.score >= s.max_score and not s.missing_points for s in scores)
    if is_perfect:
        feedback = "모든 채점 항목에서 완벽한 이해를 보여주었습니다. 훌륭합니다!"
        return {**state, "feedback": feedback}

    parts: list[str] = []

    # ── 필수 보완 (60% 미만) ─────────────────────────────────────────────────
    critical = [s for s in scores if s.score < s.max_score * 0.6]
    if critical:
        parts.append("【필수 보완】핵심 내용이 부족한 항목입니다:")
        for s in critical:
            if s.missing_points:
                for point in s.missing_points[:3]:
                    parts.append(f"  - {point}")
            else:
                parts.append(
                    f"  - '{s.criterion_id}' 항목 추가 학습 필요"
                    f" (획득 {s.score:.0f}/{s.max_score:.0f}점)"
                )

    # ── 선택 보완 (60% 이상이지만 missing_points 존재) ───────────────────────
    optional = [
        s for s in scores
        if s.score >= s.max_score * 0.6 and s.missing_points
    ]
    if optional:
        parts.append("【추가 보완】보충하면 더 높은 점수를 받을 수 있습니다:")
        collected: list[str] = []
        for s in optional:
            collected.extend(s.missing_points)
        for point in collected[:5]:
            parts.append(f"  - {point}")

    # ── 모든 항목이 60% 이상이지만 missing_points도 없는 경우 ────────────────
    if not parts:
        parts.append("전반적으로 양호합니다. 세부 내용을 더 구체적으로 서술하면 만점에 가까워질 수 있습니다.")

    return {**state, "feedback": "\n".join(parts)}
