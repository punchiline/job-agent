from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    # DeepSeek 官方当前模型名：deepseek-flash / deepseek-v4-pro（旧名 deepseek-chat 已停用）
    llm_model: str = "deepseek-flash"
    # DeepSeek V4 默认开启思考模式，思考内容走 reasoning_content，SSE 只取 content 会先空白一会儿
    llm_disable_thinking: bool = True

    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    pg_dsn: str = "postgresql://job:job@localhost:5432/job_agent"
    # 不能用 MILVUS_URI：pymilvus 在 import 时会 load_dotenv() 并把它当服务端 http 地址解析
    milvus_db_path: str = str(BASE_DIR / "data" / "milvus.db")
    chunks_path: str = str(BASE_DIR / "data" / "index" / "chunks.jsonl")
    collection: str = "job_chunks"
    # 是否启用 Cross-encoder 重排；消融评测时可关掉对比
    enable_rerank: bool = True

    @property
    def sqlalchemy_url(self) -> str:
        return self.pg_dsn.replace("postgresql://", "postgresql+asyncpg://", 1)


@lru_cache
def get_settings() -> Settings:
    return Settings()
