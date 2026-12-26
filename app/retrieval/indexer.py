import json
import re
from pathlib import Path

from app.config import get_settings
from app.llm.embeddings import embed_texts
from app.retrieval.store import JobStore

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def chunk_text(text: str, size: int = 450, overlap: int = 60) -> list[str]:
    """按 Markdown 标题/段落结构切块，并给每块带上标题路径作为上下文。

    相比定长滑动窗口：不会把一个章节从中间劈开，且每块自带所属标题，
    检索和喂给 LLM 时语义更完整。
    """
    lines = text.splitlines()
    headings: dict[int, str] = {}
    sections: list[tuple[str, list[str]]] = []
    path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if buf:
            sections.append((" / ".join(path), buf))
            buf = []

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            flush()
            level = len(m.group(1))
            headings[level] = m.group(2).strip()
            path = [headings[k] for k in sorted(headings) if k <= level]
        else:
            buf.append(line)
    flush()

    chunks: list[str] = []
    for prefix, body in sections:
        content = "\n".join(body).strip()
        if not content:
            continue
        head = f"[{prefix}]\n" if prefix else ""
        if len(head) + len(content) <= size:
            chunks.append(head + content)
            continue
        # 单个章节过长时，按段落/定长再切，并保留标题路径
        start = 0
        limit = size - len(head)
        while start < len(content):
            end = min(start + limit, len(content))
            if end < len(content):
                nl = content.rfind("\n", start, end)
                if nl > start + limit // 2:
                    end = nl
            chunks.append(head + content[start:end].strip())
            if end == len(content):
                break
            start = max(end - overlap, start + 1)
    return chunks


def build_index(data_dir: str, reset: bool = True) -> dict:
    s = get_settings()
    files = sorted(Path(data_dir).glob("*.md")) + sorted(Path(data_dir).glob("*.txt"))
    docs: list[dict] = []
    for f in files:
        for i, chunk in enumerate(chunk_text(f.read_text(encoding="utf-8"))):
            docs.append({"text": chunk, "source": f"{f.name}#{i + 1}"})
    if not docs:
        raise SystemExit(f"{data_dir} 下没有找到 .md / .txt 文件")

    vectors = embed_texts([d["text"] for d in docs])
    rows = [
        {"id": i, "vector": v, "text": d["text"], "source": d["source"]}
        for i, (d, v) in enumerate(zip(docs, vectors))
    ]

    store = JobStore(dim=s.embedding_dim)
    store.ensure_collection(reset=reset)
    inserted = store.insert(rows)

    # 落盘 chunk 缓存：BM25 与重排需要原文，评测时也不用重新解析
    out = Path(s.chunks_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(
                json.dumps(
                    {"id": r["id"], "text": r["text"], "source": r["source"]},
                    ensure_ascii=False,
                )
                + "\n"
            )

    return {
        "files": len(files),
        "chunks": len(rows),
        "inserted": inserted,
        "chunks_path": str(out),
    }
