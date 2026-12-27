import json
import logging
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.llm.embeddings import embed_texts
from app.llm.rerank import rerank
from app.retrieval.store import JobStore

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    """中文按单字、英文数字按词，简单但够用；可换 jieba 后做消融对比。"""
    tokens: list[str] = []
    buf = ""
    for ch in text.lower():
        if ch.isascii() and ch.isalnum():
            buf += ch
            continue
        if buf:
            tokens.append(buf)
            buf = ""
        if "\u4e00" <= ch <= "\u9fff":
            tokens.append(ch)
    if buf:
        tokens.append(buf)
    return tokens


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion：只用排名，不用各路的分数，天然适配不同量纲。"""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self) -> None:
        s = get_settings()
        chunks_file = Path(s.chunks_path)
        self.chunks: list[dict] = []
        if chunks_file.exists():
            self.chunks = [
                json.loads(line)
                for line in chunks_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = (
            BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
            if self.chunks
            else None
        )
        self.store: JobStore | None = None

    def _store(self) -> JobStore:
        if self.store is None:
            self.store = JobStore()
        return self.store

    def dense(self, query: str, k: int = 10) -> list[int]:
        if not self.chunks:
            return []
        vec = embed_texts([query])[0]
        return [h["id"] for h in self._store().search(vec, top_k=k)]

    def sparse(self, query: str, k: int = 10) -> list[int]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i]["id"] for i in ranked if scores[i] > 0]

    def search(self, query: str, top_k: int = 5, use_rerank: bool | None = None) -> list[dict]:
        """混合检索 → RRF 融合 →（可选）Cross-encoder 重排。向量接口异常时降级 BM25。"""
        try:
            dense_ids = self.dense(query, 10)
        except Exception as exc:  # noqa: BLE001  # 外部 embedding 超时/故障不应拖垮整个工具
            logger.warning("dense retrieval failed, fallback to BM25 only: %s", exc)
            dense_ids = []
        sparse_ids = self.sparse(query, 10)
        fused = _rrf([dense_ids, sparse_ids])
        ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[: max(top_k * 3, 10)]

        cand_ids = [i for i, _ in ranked if i in self.by_id]
        if use_rerank is None:
            use_rerank = get_settings().enable_rerank
        if use_rerank and cand_ids:
            try:
                pairs = rerank(query, [self.by_id[i]["text"] for i in cand_ids], top_k)
                out = []
                for idx, score in pairs:
                    c = self.by_id[cand_ids[idx]]
                    out.append(
                        {
                            "id": c["id"],
                            "score": score,
                            "text": c["text"],
                            "source": c["source"],
                            "stage": "rerank",
                        }
                    )
                return out
            except Exception as exc:  # noqa: BLE001  # 重排不可用则降级到 RRF，检索不中断
                logger.warning("rerank failed, fallback to RRF: %s", exc)

        return [
            {
                "id": i,
                "score": sc,
                "text": self.by_id[i]["text"],
                "source": self.by_id[i]["source"],
                "stage": "rrf" if dense_ids else "bm25_fallback",
            }
            for i, sc in ranked[:top_k]
            if i in self.by_id
        ]


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever()
