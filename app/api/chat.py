import json
import time
import uuid

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk, HumanMessage
from sqlalchemy import select, text

from app.db import SessionLocal
from app.models import Conversation, Message
from app.schemas import ChatIn, ConversationOut, MessageOut

router = APIRouter(prefix="/api")


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _get_conversation(session, conversation_id: uuid.UUID) -> Conversation:
    conv = await session.get(Conversation, conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    return conv


@router.post("/conversations", response_model=ConversationOut)
async def create_conversation() -> dict:
    async with SessionLocal() as session:
        conv = Conversation()
        session.add(conv)
        await session.commit()
        return {
            "id": str(conv.id),
            "title": conv.title,
            "created_at": conv.created_at,
        }


@router.get("/conversations", response_model=list[ConversationOut])
async def list_conversations() -> list[dict]:
    async with SessionLocal() as session:
        rows = (
            await session.scalars(
                select(Conversation).order_by(Conversation.created_at.desc())
            )
        ).all()
        return [
            {"id": str(c.id), "title": c.title, "created_at": c.created_at}
            for c in rows
        ]


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conversation_id: uuid.UUID) -> None:
    async with SessionLocal() as session:
        conv = await _get_conversation(session, conversation_id)
        # LangGraph checkpointer 表按 thread_id 独立存储、没有外键，删会话时需手动清理避免残留膨胀
        tid = str(conversation_id)
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            await session.execute(text(f"DELETE FROM {table} WHERE thread_id = :tid"), {"tid": tid})
        await session.delete(conv)
        await session.commit()


@router.get(
    "/conversations/{conversation_id}/messages", response_model=list[MessageOut]
)
async def list_messages(conversation_id: uuid.UUID) -> list[dict]:
    async with SessionLocal() as session:
        await _get_conversation(session, conversation_id)
        rows = (
            await session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation_id)
                .order_by(Message.created_at)
            )
        ).all()
        return [{"role": m.role, "content": m.content} for m in rows]


@router.post("/conversations/{conversation_id}/chat/stream")
async def chat_stream(
    conversation_id: uuid.UUID, body: ChatIn, request: Request
) -> StreamingResponse:
    """SSE 流式对话。Agent 的会话状态由 LangGraph checkpointer 按 thread_id 持久化。"""
    async with SessionLocal() as session:
        conv = await _get_conversation(session, conversation_id)
        # 首条用户消息自动作为会话标题，前端会话列表才有辨识度
        if conv.title == "新对话":
            conv.title = body.message.strip().replace("\n", " ")[:24]
        session.add(
            Message(conversation_id=conversation_id, role="user", content=body.message)
        )
        await session.commit()

    graph = request.app.state.graph
    config = {"configurable": {"thread_id": str(conversation_id)}}

    async def gen():
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        # 按 LLM 消息 id 收集回答，剔除工具调用中间消息的前言，只把最终回答落库
        parts_by_msg: dict[str, list[str]] = {}
        tc_msg_ids: set[str] = set()
        last_streamed_msg: str | None = None
        seen_tools: set[str] = set()
        last_intent = ""
        # 按 LLM 调用 id 记录 usage，避免同一条消息的多个 chunk 重复累计
        usage_answer: dict[str, dict] = {}
        usage_classify: dict[str, dict] = {}

        def _sum_usage(bucket: dict[str, dict]) -> dict:
            out = {"input_tokens": 0, "output_tokens": 0, "cache_read": 0}
            for u in bucket.values():
                out["input_tokens"] += int(u.get("input_tokens") or 0)
                out["output_tokens"] += int(u.get("output_tokens") or 0)
                details = u.get("input_token_details") or {}
                out["cache_read"] += int(details.get("cache_read") or 0)
            return out

        yield sse("start", {"conversation_id": str(conversation_id)})
        try:
            async for mode, payload in graph.astream(
                {"messages": [HumanMessage(content=body.message)]},
                config,
                stream_mode=["messages", "updates"],
            ):
                if mode == "updates":
                    # 路由结果作为独立事件推给前端和评测脚本，不混进正文 token
                    if isinstance(payload, dict) and "classify" in payload:
                        last_intent = payload["classify"].get("intent", "")
                        yield sse("intent", {"intent": last_intent})
                    continue

                chunk, meta = payload
                node = (meta or {}).get("langgraph_node", "")
                if getattr(chunk, "usage_metadata", None):
                    msg_key = chunk.id or str(id(chunk))
                    if node == "classify":
                        usage_classify[msg_key] = chunk.usage_metadata
                    else:
                        usage_answer[msg_key] = chunk.usage_metadata
                # 只推业务回答节点：classify 是分类 JSON，run_tools 产出的是 ToolMessage（检索原文）
                if node == "classify" or not isinstance(chunk, AIMessageChunk):
                    continue
                for call in getattr(chunk, "tool_calls", None) or []:
                    call_id = call.get("id")
                    if call.get("name") and call_id and call_id not in seen_tools:
                        seen_tools.add(call_id)
                        yield sse("tool", {"name": call["name"], "args": call.get("args", {})})
                msg_id = chunk.id or "default"
                if chunk.tool_calls or getattr(chunk, "tool_call_chunks", None):
                    tc_msg_ids.add(msg_id)
                if msg_id in tc_msg_ids:
                    # 工具调用消息的前言不进入最终回答正文
                    continue
                text = chunk.content if isinstance(chunk.content, str) else ""
                if text:
                    if ttft_ms is None:
                        ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
                    parts_by_msg.setdefault(msg_id, []).append(text)
                    # 若前面推过工具前言，切换段落前补换行，避免前言和 Markdown 标题粘在一起
                    if last_streamed_msg is not None and last_streamed_msg != msg_id:
                        yield sse("token", {"text": "\n\n"})
                    last_streamed_msg = msg_id
                    yield sse("token", {"text": text})
        except Exception as exc:  # noqa: BLE001
            yield sse("error", {"message": str(exc)})
            return

        final_text = "".join(
            "".join(v) for k, v in parts_by_msg.items() if k not in tc_msg_ids
        )
        async with SessionLocal() as session:
            session.add(
                Message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=final_text,
                )
            )
            await session.commit()
        u_ans = _sum_usage(usage_answer)
        u_cls = _sum_usage(usage_classify)
        yield sse(
            "done",
            {
                "intent": last_intent,
                "ttft_ms": ttft_ms,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "tool_calls": len(seen_tools),
                "usage": {
                    "input_tokens": u_ans["input_tokens"] + u_cls["input_tokens"],
                    "output_tokens": u_ans["output_tokens"] + u_cls["output_tokens"],
                    "cache_read": u_ans["cache_read"] + u_cls["cache_read"],
                },
                "answer_usage": u_ans,
                "classify_usage": u_cls,
            },
        )

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            # 部署到 Nginx 后面时必须带这个头，否则 SSE 会被整段缓冲
            "X-Accel-Buffering": "no",
        },
    )
