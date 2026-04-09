def build_scoring_prompt(question: str, answer: str, criterion: dict) -> str:
    keywords_str = ", ".join(criterion.get("keywords", [])) or "없음"

    return f"""당신은 교육 전문가입니다. 아래 루브릭 항목에 따라 학생 답안을 채점하세요.

## 채점 규칙
- 반드시 JSON 형식으로만 응답하세요.
- 다른 설명이나 주석을 포함하지 마세요.
- score는 0 이상 {criterion['max_score']} 이하의 숫자입니다.

## 채점 항목
- 항목명: {criterion['name']}
- 배점: {criterion['max_score']}점
- 채점 기준: {criterion['description']}
- 핵심 키워드: {keywords_str}

## 문제
{question}

## 학생 답안
{answer}

## 출력 형식 (예시)
{{
  "score": 3,
  "rationale": "빛 반응의 주요 과정을 설명했으나 NADPH 생성 언급이 없음",
  "matched_keywords": ["틸라코이드", "ATP"],
  "missing_points": ["NADPH 생성 미언급", "광분해 과정 누락"]
}}

## 채점 결과
"""
