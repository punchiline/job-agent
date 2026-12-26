from pathlib import Path

from pymilvus import MilvusClient

from app.config import get_settings


def _new_client() -> MilvusClient:
    uri = get_settings().milvus_db_path
    Path(uri).parent.mkdir(parents=True, exist_ok=True)
    return MilvusClient(uri=uri)


class JobStore:
    """Milvus Lite 封装（本地文件）。以后切集群版只改 _new_client 的 uri/token。"""

    def __init__(self, collection: str | None = None, dim: int | None = None):
        s = get_settings()
        self.collection = collection or s.collection
        self.dim = dim or s.embedding_dim
        self.client = _new_client()

    def ensure_collection(self, reset: bool = False) -> None:
        if reset and self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
        if not self.client.has_collection(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                dimension=self.dim,
                metric_type="COSINE",
            )
        # pymilvus 3.x 新建/重启后 collection 处于 released 状态，检索前必须 load
        self.client.load_collection(collection_name=self.collection)

    def insert(self, rows: list[dict]) -> int:
        if not rows:
            return 0
        res = self.client.insert(collection_name=self.collection, data=rows)
        return int(res.get("insert_count", len(rows)))

    def search(self, vector: list[float], top_k: int = 5) -> list[dict]:
        # 进程重启后 new client 时 collection 可能仍是 released，load 幂等且开销很低
        self.client.load_collection(collection_name=self.collection)
        hits = self.client.search(
            collection_name=self.collection,
            data=[vector],
            limit=top_k,
            output_fields=["text", "source"],
        )[0]
        return [
            {
                "id": h["id"],
                "score": h["distance"],
                "text": h["entity"]["text"],
                "source": h["entity"]["source"],
            }
            for h in hits
        ]
