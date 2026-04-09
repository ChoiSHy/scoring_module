from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.scoring_router import router as scoring_router

app = FastAPI(
    title="서술형 자동 채점 API",
    description="LangGraph 기반 루브릭 채점 시스템",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(scoring_router)


@app.get("/health")
async def health_check():
    return {"status": "ok"}
