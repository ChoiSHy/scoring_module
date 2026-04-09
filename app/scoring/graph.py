from langgraph.graph import StateGraph, END

from app.scoring.state import ScoringState
from app.scoring.nodes.preprocess import preprocess_node
from app.scoring.nodes.parse_rubric import parse_rubric_node
from app.scoring.nodes.score_criteria import score_criteria_node
from app.scoring.nodes.aggregate_score import aggregate_score_node
from app.scoring.nodes.evaluate_confidence import evaluate_confidence_node
from app.scoring.nodes.generate_feedback import generate_feedback_node
from app.scoring.nodes.format_result import format_result_node

MAX_RETRY = 2


def should_retry(state: ScoringState) -> str:
    """채점 오류 발생 시 재시도 여부 결정"""
    has_error = any(
        "채점 오류" in s.rationale
        for s in state.get("criterion_scores", [])
    )
    retry_count = state.get("retry_count", 0)

    if has_error and retry_count < MAX_RETRY:
        return "retry"
    return "aggregate"


def _increment_retry(state: ScoringState) -> ScoringState:
    return {**state, "retry_count": state.get("retry_count", 0) + 1}


def build_scoring_graph() -> StateGraph:
    graph = StateGraph(ScoringState)

    # 노드 등록
    graph.add_node("preprocess", preprocess_node)
    graph.add_node("parse_rubric", parse_rubric_node)
    graph.add_node("score_criteria", score_criteria_node)
    graph.add_node("increment_retry", _increment_retry)
    graph.add_node("aggregate_score", aggregate_score_node)
    graph.add_node("evaluate_confidence", evaluate_confidence_node)
    graph.add_node("generate_feedback", generate_feedback_node)
    graph.add_node("format_result", format_result_node)

    # 엣지 연결
    graph.set_entry_point("preprocess")
    graph.add_edge("preprocess", "parse_rubric")
    graph.add_edge("parse_rubric", "score_criteria")

    # 조건부 엣지: 채점 오류 시 재시도
    graph.add_conditional_edges(
        "score_criteria",
        should_retry,
        {
            "retry": "increment_retry",
            "aggregate": "aggregate_score",
        },
    )
    graph.add_edge("increment_retry", "score_criteria")

    graph.add_edge("aggregate_score", "evaluate_confidence")
    graph.add_edge("evaluate_confidence", "generate_feedback")
    graph.add_edge("generate_feedback", "format_result")
    graph.add_edge("format_result", END)

    return graph.compile()


# 싱글턴으로 관리
scoring_graph = build_scoring_graph()
