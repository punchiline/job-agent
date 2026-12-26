
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app import models  # noqa: F401  # 确保表注册到 Base.metadata
from app.agent.graph import build_graph
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.config import BASE_DIR, get_settings
from app.db import Base, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncPostgresSaver.from_conn_string(get_settings().pg_dsn) as saver:
        await saver.setup()
        app.state.graph = build_graph(checkpointer=saver)
        yield

    await engine.dispose()


app = FastAPI(title="Offer 陪跑 Agent", lifespan=lifespan)
app.include_router(health_router)
app.include_router(chat_router)
app.mount("/", StaticFiles(directory=BASE_DIR / "frontend", html=True), name="frontend")
