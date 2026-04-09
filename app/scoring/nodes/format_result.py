from datetime import datetime, timezone
from app.scoring.state import ScoringState


def format_result_node(state: ScoringState) -> ScoringState:
    criterion_scores = [
        {
            "criterion_id":     s.criterion_id,
            "score":            s.score,
            "max_score":        s.max_score,
            "rationale":        s.rationale,
            "matched_keywords": s.matched_keywords,
            "missing_points":   s.missing_points,
            "confidence":       s.confidence,
            "parse_method":     s.parse_method,
        }
        for s in state["criterion_scores"]
    ]

    formatted_result = {
        "request_id":         state["request_id"],
        "student_id":         state["student_answer"]["student_id"],
        "question_id":        state["question"]["id"],
        "total_score":        state["total_score"],
        "max_score":          state["rubric"]["total_score"],
        "score_summary":      state["score_summary"],
        "criterion_scores":   criterion_scores,
        "feedback":           state["feedback"],
        "overall_confidence": state.get("overall_confidence", 0.0),
        "confidence_level":   state.get("confidence_level", "LOW"),
        "confidence_summary": state.get("confidence_summary", ""),
        "answer_language":    state["answer_language"],
        "status":             "completed",
        "scored_at":          datetime.now(timezone.utc).isoformat(),
    }

    return {**state, "formatted_result": formatted_result}
