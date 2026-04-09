from app.scoring.state import ScoringState


def aggregate_score_node(state: ScoringState) -> ScoringState:
    scores = state["criterion_scores"]
    total = sum(s.score for s in scores)
    max_total = state["rubric"]["total_score"]

    ratio = total / max_total if max_total > 0 else 0

    if ratio >= 0.9:
        grade = "우수"
    elif ratio >= 0.7:
        grade = "양호"
    elif ratio >= 0.5:
        grade = "보통"
    else:
        grade = "미흡"

    summary = f"총점: {total:.1f}/{max_total} ({grade})"

    return {**state, "total_score": total, "score_summary": summary}
