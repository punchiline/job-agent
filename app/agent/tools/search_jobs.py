from langchain_core.tools import tool

from app.retrieval.retriever import get_retriever


@tool
def search_jobs(query: str, k: int = 3) -> str:
    """检索与 query 最相关的岗位 JD，返回来源和正文片段。用于岗位匹配。"""
    results = get_retriever().search(query, top_k=k)
    if not results:
        return "没有检索到相关岗位。"
    return "\n\n".join(
        f"[{r['source']}] (score={r['score']:.4f})\n{r['text']}" for r in results
    )
