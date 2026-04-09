from app.scoring.state import ScoringState


def parse_rubric_node(state: ScoringState) -> ScoringState:
    rubric = state["rubric"]
    criteria = rubric.get("criteria", [])

    parsed = []
    for c in criteria:
        parsed.append({
            "id": c["id"],
            "name": c["name"],
            "max_score": c["score"],
            "description": c["description"],
            "keywords": c.get("keywords", []),
            "weight": c["score"] / rubric["total_score"],
        })

    return {**state, "parsed_criteria": parsed}
