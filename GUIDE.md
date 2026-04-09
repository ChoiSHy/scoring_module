# 서술형 시험 자동 채점 시스템 구축 가이드

> **대상 모델:** EXAONE 4.0-32B-Instruct (운영) / EXAONE 4.0-1.2B Q4_K_M (로컬 개발)  
> **핵심 프레임워크:** LangGraph + FastAPI  
> **진입점:** API Gateway → Scoring API 수신 시점

---

## 1. 시스템 개요

서술형 채점은 단순 키워드 매칭이 아닌 **루브릭 기반 다단계 평가**가 필요하다.  
LangGraph는 이 채점 흐름을 **상태 기반 그래프(StateGraph)** 로 표현하여 각 평가 단계를 노드로 분리하고, 조건부 엣지(conditional edge)로 분기 처리를 명확하게 구성할 수 있다.

### 전체 흐름 요약

```
API Gateway
    │
    ▼
[POST /api/scoring/essay]  ← Spring Boot Gateway
    │  문제 + 루브릭 + 학생 답안
    ▼
FastAPI scoring-api
    │
    ▼
LangGraph ScoringGraph 실행
    │
    ├─ 전처리 노드
    ├─ 루브릭 분해 노드
    ├─ 항목별 채점 노드 (병렬 또는 순차)
    ├─ 종합 판정 노드
    └─ 결과 포맷팅 노드
    │
    ▼
채점 결과 반환 (JSON)
    │
    ▼
API Gateway → Spring Boot → DB 저장
```

---

## 2. 수신 데이터 명세 (Entry Point)

API Gateway로부터 scoring-api가 수신하는 요청 형식이다.

```
POST /api/scoring/essay
Content-Type: application/json
```

```json
{
  "request_id": "uuid-v4",
  "question": {
    "id": "Q001",
    "content": "광합성의 과정을 빛 반응과 암반응으로 나누어 설명하시오.",
    "subject": "생명과학",
    "grade": 11,
    "max_score": 10
  },
  "rubric": {
    "total_score": 10,
    "criteria": [
      {
        "id": "C1",
        "name": "빛 반응 설명",
        "score": 4,
        "description": "엽록체 틸라코이드에서 일어나는 빛 에너지 흡수, ATP/NADPH 생성, 광분해 과정을 포함해야 함",
        "keywords": ["틸라코이드", "ATP", "NADPH", "광분해", "산소"]
      },
      {
        "id": "C2",
        "name": "암반응 설명",
        "score": 4,
        "description": "스트로마에서 일어나는 캘빈 회로, CO2 고정, G3P 생성 과정을 포함해야 함",
        "keywords": ["스트로마", "캘빈 회로", "CO2 고정", "G3P", "RuBP"]
      },
      {
        "id": "C3",
        "name": "두 반응의 연계성",
        "score": 2,
        "description": "빛 반응 산물(ATP, NADPH)이 암반응에 사용됨을 명시해야 함"
      }
    ]
  },
  "student_answer": {
    "student_id": "STU-2024-001",
    "content": "광합성은 엽록체에서 일어나며 빛 반응과 암반응으로 나뉜다...",
    "submitted_at": "2025-04-09T10:30:00Z"
  }
}
```

---

## 3. LangGraph 상태 설계

### 3.1 그래프 상태 (GraphState)

LangGraph의 `TypedDict` 기반 상태 객체로, 모든 노드가 공유하는 채점 컨텍스트이다.

```python
# app/scoring/state.py

from typing import TypedDict, Optional, List
from dataclasses import dataclass

@dataclass
class CriterionScore:
    criterion_id: str
    score: float
    max_score: float
    rationale: str
    matched_keywords: List[str]
    missing_points: List[str]

class ScoringState(TypedDict):
    # 입력
    request_id: str
    question: dict
    rubric: dict
    student_answer: dict

    # 전처리 결과
    preprocessed_answer: str
    answer_language: str          # ko / en

    # 루브릭 분해 결과
    parsed_criteria: List[dict]

    # 항목별 채점 결과
    criterion_scores: List[CriterionScore]

    # 종합 판정
    total_score: float
    score_summary: str
    feedback: str

    # 메타
    error: Optional[str]
    retry_count: int
```

---

## 4. LangGraph 노드 구성

### 4.1 그래프 전체 구조

```
[START]
  │
  ▼
preprocess_node          # 답안 정제, 언어 감지
  │
  ▼
parse_rubric_node        # 루브릭 항목 파싱 및 구조화
  │
  ▼
score_criteria_node      # 항목별 LLM 채점 (핵심 노드)
  │
  ├─ (오류 발생) ──────► retry_node ──► score_criteria_node (재시도)
  │
  ▼
aggregate_score_node     # 점수 합산 및 종합 판정
  │
  ▼
generate_feedback_node   # 학생 피드백 생성
  │
  ▼
format_result_node       # 응답 포맷팅
  │
  ▼
[END]
```

### 4.2 각 노드 상세

#### preprocess_node

답안의 불필요한 공백, 특수문자 정제 및 언어 감지를 담당한다.  
LLM 호출 없이 Python 로직으로만 처리한다.

```python
# app/scoring/nodes/preprocess.py

import re
from app.scoring.state import ScoringState

def preprocess_node(state: ScoringState) -> ScoringState:
    raw = state["student_answer"]["content"]

    # 연속 공백 및 특수문자 정제
    cleaned = re.sub(r'\s+', ' ', raw).strip()
    cleaned = re.sub(r'[^\w\s가-힣.,?!;:()\[\]]', '', cleaned)

    # 한국어 비율로 언어 감지
    korean_chars = len(re.findall(r'[가-힣]', cleaned))
    total_chars = len(cleaned.replace(' ', ''))
    lang = "ko" if total_chars > 0 and (korean_chars / total_chars) > 0.3 else "en"

    return {
        **state,
        "preprocessed_answer": cleaned,
        "answer_language": lang,
        "error": None
    }
```

#### parse_rubric_node

루브릭 criteria 배열을 LangGraph 내부 처리에 최적화된 형태로 변환한다.  
입력 JSON을 그대로 사용하지 않고 채점 프롬프트 생성에 필요한 형식으로 재구성한다.

```python
# app/scoring/nodes/parse_rubric.py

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
            "weight": c["score"] / rubric["total_score"]
        })

    return {**state, "parsed_criteria": parsed}
```

#### score_criteria_node (핵심)

각 루브릭 항목에 대해 LLM에 채점을 요청하는 핵심 노드이다.  
항목별로 개별 LLM 호출을 수행하여 채점 근거를 명확하게 분리한다.

```python
# app/scoring/nodes/score_criteria.py

import json
from langchain_community.llms import Ollama  # 로컬
# from langchain_openai import ChatOpenAI    # vLLM OpenAI 호환 엔드포인트 사용 시
from app.scoring.state import ScoringState, CriterionScore
from app.scoring.prompts import build_scoring_prompt

def score_criteria_node(state: ScoringState) -> ScoringState:
    llm = Ollama(
        model="hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M",
        temperature=0.1,      # 채점은 일관성 중요 → 낮은 온도
        num_predict=512,
    )

    question = state["question"]["content"]
    answer = state["preprocessed_answer"]
    results = []

    for criterion in state["parsed_criteria"]:
        prompt = build_scoring_prompt(question, answer, criterion)

        try:
            raw_output = llm.invoke(prompt)
            parsed = _parse_llm_output(raw_output, criterion)
            results.append(parsed)
        except Exception as e:
            # 파싱 실패 시 0점 처리하고 오류 기록
            results.append(CriterionScore(
                criterion_id=criterion["id"],
                score=0.0,
                max_score=criterion["max_score"],
                rationale=f"채점 오류: {str(e)}",
                matched_keywords=[],
                missing_points=[]
            ))

    return {**state, "criterion_scores": results, "retry_count": state.get("retry_count", 0)}


def _parse_llm_output(raw: str, criterion: dict) -> CriterionScore:
    """
    LLM 출력에서 JSON 블록 추출 및 파싱.
    소형 모델(1.2B)은 포맷 불안정 → 다중 패턴 파싱 적용
    """
    import re

    # JSON 블록 추출 시도
    json_match = re.search(r'\{.*?\}', raw, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group())
            score = min(float(data.get("score", 0)), criterion["max_score"])
            return CriterionScore(
                criterion_id=criterion["id"],
                score=score,
                max_score=criterion["max_score"],
                rationale=data.get("rationale", ""),
                matched_keywords=data.get("matched_keywords", []),
                missing_points=data.get("missing_points", [])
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
        missing_points=[]
    )
```

#### aggregate_score_node

항목별 점수를 합산하고 등급을 판정한다.

```python
# app/scoring/nodes/aggregate_score.py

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
```

#### generate_feedback_node

학생 피드백을 생성하는 노드이다. 채점 결과 기반으로 간결한 피드백을 작성한다.  
운영 환경에서는 32B 모델, 로컬 테스트에서는 1.2B로 대체 가능하다.

```python
# app/scoring/nodes/generate_feedback.py

def generate_feedback_node(state: ScoringState) -> ScoringState:
    scores = state["criterion_scores"]
    weak_criteria = [s for s in scores if s.score < s.max_score * 0.6]

    if not weak_criteria:
        feedback = "모든 채점 항목에서 충분한 이해를 보여주었습니다."
        return {**state, "feedback": feedback}

    # 부족한 항목만 피드백 생성 (LLM 호출 비용 절감)
    missing_points = []
    for s in weak_criteria:
        missing_points.extend(s.missing_points)

    feedback_parts = ["다음 내용을 보완하면 더 좋은 점수를 받을 수 있습니다:"]
    for point in missing_points[:5]:  # 최대 5개
        feedback_parts.append(f"- {point}")

    return {**state, "feedback": "\n".join(feedback_parts)}
```

---

## 5. 프롬프트 설계

### 5.1 채점 프롬프트 템플릿

소형 모델(1.2B)은 Few-shot 예시가 반드시 필요하다.  
출력 형식을 강제하여 파싱 실패를 최소화한다.

```python
# app/scoring/prompts.py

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
```

---

## 6. LangGraph 그래프 조립

```python
# app/scoring/graph.py

from langgraph.graph import StateGraph, END
from app.scoring.state import ScoringState
from app.scoring.nodes.preprocess import preprocess_node
from app.scoring.nodes.parse_rubric import parse_rubric_node
from app.scoring.nodes.score_criteria import score_criteria_node
from app.scoring.nodes.aggregate_score import aggregate_score_node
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


def build_scoring_graph() -> StateGraph:
    graph = StateGraph(ScoringState)

    # 노드 등록
    graph.add_node("preprocess", preprocess_node)
    graph.add_node("parse_rubric", parse_rubric_node)
    graph.add_node("score_criteria", score_criteria_node)
    graph.add_node("aggregate_score", aggregate_score_node)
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
            "retry": "score_criteria",   # 재시도
            "aggregate": "aggregate_score"
        }
    )

    graph.add_edge("aggregate_score", "generate_feedback")
    graph.add_edge("generate_feedback", "format_result")
    graph.add_edge("format_result", END)

    return graph.compile()


# 싱글턴으로 관리
scoring_graph = build_scoring_graph()
```

---

## 7. FastAPI 엔드포인트

```python
# app/api/scoring_router.py

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.scoring.graph import scoring_graph

router = APIRouter(prefix="/api/scoring", tags=["scoring"])

class ScoringRequest(BaseModel):
    request_id: str
    question: dict
    rubric: dict
    student_answer: dict

class ScoringResponse(BaseModel):
    request_id: str
    student_id: str
    total_score: float
    max_score: float
    score_summary: str
    criterion_scores: list
    feedback: str
    status: str

@router.post("/essay", response_model=ScoringResponse)
async def score_essay(request: ScoringRequest):
    initial_state = {
        "request_id": request.request_id,
        "question": request.question,
        "rubric": request.rubric,
        "student_answer": request.student_answer,
        "preprocessed_answer": "",
        "answer_language": "ko",
        "parsed_criteria": [],
        "criterion_scores": [],
        "total_score": 0.0,
        "score_summary": "",
        "feedback": "",
        "error": None,
        "retry_count": 0
    }

    try:
        result = await scoring_graph.ainvoke(initial_state)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"채점 처리 오류: {str(e)}")

    return ScoringResponse(
        request_id=result["request_id"],
        student_id=result["student_answer"]["student_id"],
        total_score=result["total_score"],
        max_score=result["rubric"]["total_score"],
        score_summary=result["score_summary"],
        criterion_scores=[
            {
                "criterion_id": s.criterion_id,
                "score": s.score,
                "max_score": s.max_score,
                "rationale": s.rationale,
                "matched_keywords": s.matched_keywords,
                "missing_points": s.missing_points
            }
            for s in result["criterion_scores"]
        ],
        feedback=result["feedback"],
        status="completed"
    )
```

---

## 8. 인프라 구성

### 8.1 서비스 역할 분리

| 서버 | 역할 | 모델 |
|------|------|------|
| LLM 추론 서버 | vLLM + EXAONE 32B 서빙 | EXAONE-4.0-32B-Instruct |
| scoring-api | LangGraph 채점 오케스트레이션 | FastAPI |
| 로컬 개발 | Ollama + 1.2B GGUF | EXAONE-4.0-1.2B Q4_K_M |

### 8.2 로컬 개발 환경 (Ollama)

```python
# 로컬: Ollama 직접 연결
llm = Ollama(
    model="hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M",
    base_url="http://localhost:11434",
    temperature=0.1,
)
```

### 8.3 운영 환경 (vLLM OpenAI 호환)

```python
# 운영: vLLM은 OpenAI 호환 엔드포인트 제공
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="LGAI-EXAONE/EXAONE-4.0-32B-Instruct",
    base_url="http://vllm-service.ai-diagnosis.svc.cluster.local:8000/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=512,
)
```

### 8.4 환경 분리 설정

```python
# app/config.py

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    env: str = "local"               # local | production
    ollama_url: str = "http://localhost:11434"
    vllm_url: str = "http://vllm-service.ai-diagnosis.svc.cluster.local:8000/v1"
    local_model: str = "hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M"
    prod_model: str = "LGAI-EXAONE/EXAONE-4.0-32B-Instruct"

    class Config:
        env_file = ".env"

settings = Settings()

def get_llm():
    if settings.env == "local":
        from langchain_community.llms import Ollama
        return Ollama(model=settings.local_model, base_url=settings.ollama_url, temperature=0.1)
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=settings.prod_model, base_url=settings.vllm_url, api_key="EMPTY", temperature=0.1)
```

---

## 9. 의존성 및 디렉토리 구조

### 9.1 requirements.txt (핵심)

```
fastapi
uvicorn
langgraph>=0.2.0
langchain>=0.3.0
langchain-community       # Ollama 연결 (로컬)
langchain-openai          # vLLM OpenAI 호환 (운영)
pydantic>=2.0
pydantic-settings
```

### 9.2 프로젝트 디렉토리 구조

```
scoring-api/
├── app/
│   ├── api/
│   │   └── scoring_router.py
│   ├── scoring/
│   │   ├── graph.py           # LangGraph 조립
│   │   ├── state.py           # ScoringState 정의
│   │   ├── prompts.py         # 프롬프트 템플릿
│   │   └── nodes/
│   │       ├── preprocess.py
│   │       ├── parse_rubric.py
│   │       ├── score_criteria.py
│   │       ├── aggregate_score.py
│   │       ├── generate_feedback.py
│   │       └── format_result.py
│   ├── config.py
│   └── main.py
├── tests/
│   └── test_scoring_graph.py
├── .env
└── requirements.txt
```

---

## 10. 단계별 개발 로드맵

### Phase 1 — 로컬 PoC (CPU + 1.2B)

- [ ] LangGraph 기본 그래프 구성 (preprocess → score → aggregate)
- [ ] 1.2B 모델 프롬프트 튜닝 및 출력 파싱 안정화
- [ ] 단일 루브릭 항목 채점 정확도 검증
- [ ] Few-shot 예시 추가로 JSON 출력 안정화

### Phase 2 — 채점 품질 개선

- [ ] 항목별 채점 → 종합 피드백 생성 노드 추가
- [ ] 재시도 로직 (conditional edge) 구현
- [ ] 채점 결과 로깅 (MLFlow 연동)
- [ ] 7.8B 모델로 품질 비교 테스트

### Phase 3 — 운영 환경 전환 (32B)

- [ ] vLLM 서버 연결 전환 (OpenAI 호환 엔드포인트)
- [ ] 비동기 배치 채점 지원 (`ainvoke` 활용)
- [ ] Kubernetes Deployment 적용 (scoring-api 파드)
- [ ] Prometheus 메트릭 연동 (채점 소요 시간, 오류율)

### Phase 4 — Fine-Tuning (LoRA)

- [ ] 교사 채점 데이터 수집 및 정제
- [ ] LoRA 학습으로 도메인 특화 채점 모델 생성 (bf16, Fine-Tuning 서버)
- [ ] A/B 테스트: 기본 32B vs LoRA 적용 32B 채점 품질 비교

---

## 11. 주요 고려사항

### 소형 모델(1.2B) 사용 시 주의점

1.2B 모델은 JSON 포맷 출력이 불안정하다. `score_criteria_node`에서 반드시 다중 파싱 패턴(JSON 추출 → 정규식 fallback)을 적용해야 한다.  
로컬 PoC 단계에서는 Few-shot 예시를 프롬프트에 포함시켜 포맷 준수율을 높이는 것이 우선이다.

### 채점 일관성

동일 답안에 대해 채점 결과가 달라지는 문제를 방지하기 위해 `temperature=0.1`로 설정한다.  
운영 환경에서는 동일 요청에 대한 결과를 캐싱하거나, 채점 결과를 DB에 저장하여 재채점 시 비교 기준으로 활용한다.

### LangGraph 비동기 처리

FastAPI의 비동기 특성을 살리기 위해 `scoring_graph.ainvoke()`를 사용한다.  
다수의 채점 요청이 동시에 들어오는 경우 LangGraph 인스턴스를 요청마다 새로 생성하지 않고 싱글턴으로 관리한다.