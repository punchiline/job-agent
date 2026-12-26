"""检索层评测与消融：dense / BM25 / RRF / RRF+rerank。

指标：Hit@1 / Hit@3 / Hit@5（按 JD 文件命中判定，而不是按 chunk），
并统计平均耗时。golden set 见 app/eval/golden.jsonl。
"""

import json
import time
from pathlib import Path

from app.retrieval.retriever import HybridRetriever, _rrf

GOLDEN_FILE = Path(__file__).resolve().parent / "golden.jsonl"


def load_golden() -> list[dict]:
    return [
        json.loads(line)
        for line in GOLDEN_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _file_of(source: str) -> str:
    return source.split("#")[0]


def _hit_at(ranks: list[str], expected: str, k: int) -> int:
    return int(expected in ranks[:k])


def evaluate() -> dict:
    golden = load_golden()
    r = HybridRetriever()
    methods = ["dense", "bm25", "rrf", "rrf+rerank"]
    metrics = {m: {"hit@1": 0, "hit@3": 0, "hit@5": 0, "time_s": 0.0} for m in methods}

    for item in golden:
        q, expected = item["query"], item["file"]
        t0 = time.perf_counter()
        d_ids = r.dense(q, 10)
        b_ids = r.sparse(q, 10)
        fused = sorted(_rrf([d_ids, b_ids]).items(), key=lambda kv: kv[1], reverse=True)
        rrf_ids = [i for i, _ in fused[:10] if i in r.by_id]
        t_hybrid = time.perf_counter() - t0

        ranks = {
            "dense": [_file_of(r.by_id[i]["source"]) for i in d_ids if i in r.by_id],
            "bm25": [_file_of(r.by_id[i]["source"]) for i in b_ids if i in r.by_id],
            "rrf": [_file_of(r.by_id[i]["source"]) for i in rrf_ids],
        }
        # 重排用 RRF 的前 15 个候选
        t1 = time.perf_counter()
        cand = [i for i, _ in fused[:15] if i in r.by_id]
        try:
            from app.llm.rerank import rerank

            pairs = rerank(q, [r.by_id[i]["text"] for i in cand], 10)
            ranks["rrf+rerank"] = [_file_of(r.by_id[cand[idx]]["source"]) for idx, _ in pairs]
        except Exception:  # noqa: BLE001
            ranks["rrf+rerank"] = ranks["rrf"]
        t_rerank = time.perf_counter() - t1

        for m in methods:
            for k in (1, 3, 5):
                metrics[m][f"hit@{k}"] += _hit_at(ranks[m], expected, k)
        metrics["dense"]["time_s"] += t_hybrid
        metrics["bm25"]["time_s"] += t_hybrid
        metrics["rrf"]["time_s"] += t_hybrid
        metrics["rrf+rerank"]["time_s"] += t_hybrid + t_rerank

    n = len(golden)
    for m in methods:
        for k in (1, 3, 5):
            metrics[m][f"hit@{k}"] = round(metrics[m][f"hit@{k}"] / n, 3)
        metrics[m]["time_s"] = round(metrics[m]["time_s"] / n, 3)
    return {"n": n, "metrics": metrics}


def print_table(result: dict) -> None:
    print(f"golden set: {result['n']} queries")
    print(f"{'method':<14}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'avg_s':>9}")
    for m, v in result["metrics"].items():
        print(
            f"{m:<14}{v['hit@1']:>8.3f}{v['hit@3']:>8.3f}{v['hit@5']:>8.3f}{v['time_s']:>9.3f}"
        )


if __name__ == "__main__":
    print_table(evaluate())
