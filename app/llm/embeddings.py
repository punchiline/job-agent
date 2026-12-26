import httpx

from app.config import get_settings


def embed_texts(texts: list[str]) -> list[list[float]]:
    """OpenAI 兼容的 /embeddings 接口（默认硅基流动 bge-m3）。"""
    s = get_settings()
    if not s.embedding_api_key:
        raise RuntimeError("EMBEDDING_API_KEY 未配置，无法生成向量")
    url = s.embedding_base_url.rstrip("/") + "/embeddings"
    out: list[list[float]] = []
    with httpx.Client(timeout=60) as client:
        for i in range(0, len(texts), 32):
            batch = texts[i : i + 32]
            resp = client.post(
                url,
                headers={"Authorization": f"Bearer {s.embedding_api_key}"},
                json={"model": s.embedding_model, "input": batch},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            out.extend(item["embedding"] for item in sorted(data, key=lambda d: d["index"]))
    return out
