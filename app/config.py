from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    env: str = "local"  # local | production
    ollama_url: str = "http://localhost:11434"
    vllm_url: str = "http://vllm-service.ai-diagnosis.svc.cluster.local:8000/v1"
    local_model: str = "hf.co/LGAI-EXAONE/EXAONE-4.0-1.2B-GGUF:Q4_K_M"
    prod_model: str = "LGAI-EXAONE/EXAONE-4.0-32B-Instruct"

    class Config:
        env_file = ".env"


settings = Settings()


def get_llm():
    if settings.env == "local":
        from langchain_ollama import OllamaLLM
        return OllamaLLM(
            model=settings.local_model,
            base_url=settings.ollama_url,
            temperature=0.1,
            num_predict=512,
        )
    else:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.prod_model,
            base_url=settings.vllm_url,
            api_key="EMPTY",
            temperature=0.1,
            max_tokens=512,
        )
