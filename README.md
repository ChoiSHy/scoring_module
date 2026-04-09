# 서술형 자동 채점 API

LangGraph 기반 루브릭 채점 시스템. FastAPI로 채점 요청을 수신하고 LangGraph StateGraph로 채점 흐름을 처리한다.

## 기술 스택

| 구성 요소 | 선택 |
|-----------|------|
| API 프레임워크 | FastAPI |
| 채점 오케스트레이션 | LangGraph |
| LLM (로컬) | EXAONE-4.0-1.2B via Ollama |
| LLM (운영) | EXAONE-4.0-32B via vLLM |

## 프로젝트 구조

```
scoring-module/
├── app/
│   ├── main.py                  # FastAPI 앱 진입점
│   ├── config.py                # 환경별 LLM 설정
│   ├── api/
│   │   └── scoring_router.py    # POST /api/scoring/essay
│   └── scoring/
│       ├── state.py             # ScoringState, CriterionScore
│       ├── prompts.py           # LLM 채점 프롬프트
│       ├── graph.py             # LangGraph 그래프 조립
│       └── nodes/
│           ├── preprocess.py
│           ├── parse_rubric.py
│           ├── score_criteria.py
│           ├── aggregate_score.py
│           ├── generate_feedback.py
│           └── format_result.py
├── tests/
│   └── test_scoring_graph.py
├── .env
└── requirements.txt
```

## 채점 흐름

```
[START]
  │
  ▼
preprocess        # 답안 정제, 언어 감지
  │
  ▼
parse_rubric      # 루브릭 항목 구조화
  │
  ▼
score_criteria    # 항목별 LLM 채점
  │
  ├─ 오류 발생 → increment_retry → score_criteria (최대 2회 재시도)
  │
  ▼
aggregate_score   # 점수 합산, 등급 판정
  │
  ▼
generate_feedback # 학생 피드백 생성
  │
  ▼
format_result     # 응답 포맷팅
  │
  ▼
[END]
```

## 시작하기

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
```

`.env` 설정값:

```
ENV=local                          # local | production
OLLAMA_URL=http://localhost:11434
LOCAL_MODEL=hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M
```

### 3. 로컬 LLM 준비 (로컬 환경)

```bash
ollama pull hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M
```

### 4. 서버 실행

```bash
uvicorn app.main:app --reload
```

API 문서: http://localhost:8000/docs

## API

### `POST /api/scoring/essay`

**요청**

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
        "description": "틸라코이드에서 ATP/NADPH 생성 과정 포함",
        "keywords": ["틸라코이드", "ATP", "NADPH"]
      }
    ]
  },
  "student_answer": {
    "student_id": "STU-2024-001",
    "content": "광합성은 빛 반응과 암반응으로 나뉜다...",
    "submitted_at": "2025-04-09T10:30:00Z"
  }
}
```

**응답**

```json
{
  "request_id": "uuid-v4",
  "student_id": "STU-2024-001",
  "question_id": "Q001",
  "total_score": 8.0,
  "max_score": 10,
  "score_summary": "총점: 8.0/10 (양호)",
  "criterion_scores": [
    {
      "criterion_id": "C1",
      "score": 4.0,
      "max_score": 4.0,
      "rationale": "틸라코이드에서 ATP, NADPH 생성 과정을 정확히 서술함",
      "matched_keywords": ["틸라코이드", "ATP", "NADPH"],
      "missing_points": []
    }
  ],
  "feedback": "다음 내용을 보완하면 더 좋은 점수를 받을 수 있습니다:\n- RuBP 재생 과정 미언급",
  "answer_language": "ko",
  "status": "completed",
  "scored_at": "2025-04-09T10:30:05Z"
}
```

### `GET /health`

서버 상태 확인.

```json
{ "status": "ok" }
```

## 테스트

LLM 없이 Mock으로 실행 가능하다.

```bash
pytest tests/ -v
```

## 환경별 LLM 설정

| 환경 | 모델 | 연결 방식 |
|------|------|-----------|
| `local` | EXAONE-4.0-1.2B Q4_K_M | Ollama |
| `production` | EXAONE-4.0-32B-Instruct | vLLM OpenAI 호환 엔드포인트 |

운영 환경 전환 시 `.env`에서 `ENV=production`으로 변경하고 `VLLM_URL`을 설정한다.
