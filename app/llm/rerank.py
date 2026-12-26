"""Cross-encoder 重排（硅基流动 bge-reranker-v2-m3，免费）。"""

import httpx

from app.config import get_settings

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """返回 [(原文下标, 相关性分数), ...]，按分数降序。

    失败时抛异常，由调用方决定降级到 RRF 原始排序，不让检索链路整体挂掉。
    """
    if not documents:
        return []
    s = get_settings()
    url = s.embedding_base_url.rstrip("/") + "/rerank"
    resp = httpx.post(
        url,
        headers={"Authorization": f"Bearer {s.embedding_api_key}"},
        json={
            "model": DEFAULT_MODEL,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        },
        timeout=30,
    )
    resp.raise_for_status()
    return [
        (int(item["index"]), float(item["relevance_score"]))
        for item in resp.json()["results"]
    ]
