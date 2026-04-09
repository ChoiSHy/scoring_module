import json
import re

from app.config import get_llm
from app.scoring.state import ScoringState, CriterionScore
from app.scoring.prompts import build_scoring_prompt


def score_criteria_node(state: ScoringState) -> ScoringState:
    llm = get_llm()

    question = state["question"]["content"]
    answer = state["preprocessed_answer"]
    results: list[CriterionScore] = []

    for criterion in state["parsed_criteria"]:
        prompt = build_scoring_prompt(question, answer, criterion)

        try:
            raw_output = llm.invoke(prompt)
            # ChatOpenAI는 AIMessage 반환, Ollama는 str 반환
            if hasattr(raw_output, "content"):
                raw_output = raw_output.content
            parsed = _parse_llm_output(raw_output, criterion)
            results.append(parsed)
        except Exception as e:
            results.append(CriterionScore(
                criterion_id=criterion["id"],
                score=0.0,
                max_score=criterion["max_score"],
                rationale=f"채점 오류: {str(e)}",
                matched_keywords=[],
                missing_points=[],
            ))

    return {
        **state,
        "criterion_scores": results,
        "retry_count": state.get("retry_count", 0),
    }


def _parse_llm_output(raw: str, criterion: dict) -> CriterionScore:
    """
    LLM 출력에서 JSON 블록 추출 및 파싱.
    소형 모델(1.2B)은 포맷 불안정 → 다중 패턴 파싱 적용.
    파싱 방식(parse_method)을 기록하여 신뢰도 평가에 활용한다.
    """
    # JSON 블록 추출 시도
    json_match = re.search(r'\{.*?\}', raw, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            score = min(float(data.get("score", 0)), criterion["max_score"])
            rationale = data.get("rationale", "").strip()
            if not rationale:
                # 만점이면 긍정 근거, 아니면 점수만 표기
                if score >= criterion["max_score"]:
                    rationale = f"{criterion['name']} 항목의 모든 채점 기준을 충족함"
                else:
                    rationale = f"채점 완료 (획득 {score}/{criterion['max_score']}점)"
            return CriterionScore(
                criterion_id=criterion["id"],
                score=score,
                max_score=criterion["max_score"],
                rationale=rationale,
                matched_keywords=data.get("matched_keywords", []),
                missing_points=data.get("missing_points", []),
                parse_method="json",
            )
        except json.JSONDecodeError:
            pass

    # fallback: "점수: X" 패턴 추출
    score_match = re.search(r'점수[:\s]*(\d+(?:\.\d+)?)', raw)
    score = float(score_match.group(1)) if score_match else 0.0
    score = min(score, criterion["max_score"])

    return CriterionScore(
        criterion_id=criterion["id"],
        score=score,
        max_score=criterion["max_score"],
        rationale=raw[:200],
        matched_keywords=[],
        missing_points=[],
        parse_method="regex" if score_match else "error",
    )
