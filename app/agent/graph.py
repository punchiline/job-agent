import logging
import re
from typing import Literal

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent.state import AgentState
from app.agent.tools.search_jobs import search_jobs
from app.config import get_settings

logger = logging.getLogger(__name__)

SYSTEM = (
    "你是「Offer 陪跑」求职助手，面向正在找实习/校招的软件工程学生。用简体中文回答，具体、可执行，不说空话。\n"
    "简历诊断：逐条指出问题，并给出改写后的示例句。\n"
    "模拟面试：一次只问一个问题，等用户回答后再追问或点评，最后一轮给总评。\n"
    "岗位匹配：先参考检索到的岗位资料，再说明匹配点与差距。\n"
)

STAGE_HINT = {
    "chat": "",
    "resume_review": "\n当前阶段：简历诊断。先问清目标岗位，再针对简历给 3~5 条修改建议和改写示例。",
    "mock_interview": "\n当前阶段：模拟面试。一次只问一个问题，不要一次抛多个问题。",
    "job_match": (
        "\n当前阶段：岗位匹配。你可以调用 search_jobs 工具检索岗位库，"
        "自己决定要不要查、用什么关键词查、查几次（最多 3 次）。"
        "重要：工具返回的是内部参考材料，回答中严禁出现 [文件名#编号]、score=、原文段落或整段复制；"
        "必须用自己的话提炼岗位要求，再分析匹配点与差距，最后给可执行建议。"
        "如果检索失败，如实说明并请用户补充 JD，不要凭空编造岗位要求。"
    ),
}

CLASSIFY_PROMPT = (
    "你是意图分类器。结合【最近对话】判断【用户最新消息】应进入哪个分支：\n"
    "- chat：闲聊、概念解释、一般性提问（包括“什么时候开始准备实习/笔试/面试”这类时间规划问题）\n"
    "- resume_review：简历修改、项目经历润色、自我评价改写\n"
    "- mock_interview：模拟面试、出题、追问、面试点评，以及**对面试官提问的作答**（即使没有提到“面试”二字）\n"
    "- job_match：具体岗位或 JD 的匹配分析、岗位库检索、薪资地点对比、针对具体岗位库的投递建议\n"
    "规则：如果最近对话正在进行模拟面试、简历修改或岗位匹配，用户最新消息是简短作答、补充条件或追问，"
    "应延续对应分支，不要因为用户这句话本身像技术陈述就改判为 chat。\n"
    "只输出分类结果。"
)

MAX_TOOL_STEPS = 3
MAX_CONTEXT_MESSAGES = 20
MAX_TOOL_RESULT_CHARS = 3000
MAX_PER_CHUNK_CHARS = 500


class IntentOut(BaseModel):
    intent: Literal["chat", "resume_review", "mock_interview", "job_match"] = Field(
        description="对话意图分类"
    )


def _llm() -> ChatOpenAI:
    s = get_settings()
    # 只有 DeepSeek 官方接口支持 thinking 开关；换其他服务商时不传这个扩展字段
    extra = (
        {"thinking": {"type": "disabled"}}
        if s.llm_disable_thinking and "api.deepseek.com" in s.llm_base_url
        else None
    )
    return ChatOpenAI(
        model=s.llm_model,
        api_key=s.llm_api_key or "sk-placeholder",
        base_url=s.llm_base_url,
        temperature=0.3,
        extra_body=extra,
    )


def _keyword_classify(text: str) -> str:
    """LLM 不可用时的降级路由，保证服务不中断。"""
    if any(k in text for k in ("面试", "追问", "考官", "模拟")):
        return "mock_interview"
    if any(k in text for k in ("简历", "经历", "项目", "改写")):
        return "resume_review"
    if any(k in text for k in ("岗位", "JD", "招聘", "匹配", "实习")):
        return "job_match"
    return "chat"


def _last_text(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def _window(messages: list, limit: int = MAX_CONTEXT_MESSAGES) -> list:
    """控制上下文预算：只保留最近 N 条，且避免截断后留下孤立的 ToolMessage。"""
    kept = list(messages[-limit:])
    while kept and isinstance(kept[0], ToolMessage):
        kept.pop(0)
    return kept


def _classify_context(messages: list) -> str:
    """取最近几轮非工具对话作为路由上下文，避免多轮作答被当成独立概念陈述。"""
    lines: list[str] = []
    for msg in _window(messages, 8):
        if isinstance(msg, ToolMessage):
            continue
        if isinstance(msg, AIMessage) and msg.tool_calls:
            continue
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        lines.append(f"{role}：{content[:200]}")
    return "\n".join(lines[-4:])


def classify(state: AgentState) -> dict:
    """LLM 结合最近对话上下文做结构化意图识别；失败时降级到关键词路由。"""
    text = _last_text(state)
    prev_intent = state.get("intent") or ""
    ctx = _classify_context(state["messages"])
    user_block = (
        f"上一轮分支：{prev_intent or '无'}\n"
        f"最近对话：\n{ctx}\n\n"
        f"用户最新消息：{text}"
    )
    try:
        out = _llm().with_structured_output(IntentOut).invoke(
            [SystemMessage(content=CLASSIFY_PROMPT), HumanMessage(content=user_block)]
        )
        intent = out.intent
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM classify failed, fallback to keyword: %s", exc)
        intent = _keyword_classify(text)
    # 每轮开始重置工具步数，避免 checkpointer 跨轮累计
    return {"intent": intent, "tool_steps": 0}


def _answer(state: AgentState, intent: str, with_tools: bool = False) -> dict:
    messages = [
        SystemMessage(content=SYSTEM + STAGE_HINT[intent]),
        *_window(state["messages"]),
    ]
    llm = _llm()
    if with_tools:
        llm = llm.bind_tools([search_jobs])
    reply = llm.invoke(messages)
    return {"messages": [reply]}


def chat_node(state: AgentState) -> dict:
    return _answer(state, "chat")


def resume_review(state: AgentState) -> dict:
    return _answer(state, "resume_review")


def mock_interview(state: AgentState) -> dict:
    return _answer(state, "mock_interview")


def job_match(state: AgentState) -> dict:
    return _answer(state, "job_match", with_tools=True)


def run_tools(state: AgentState) -> dict:
    """执行模型发起的工具调用；单个工具失败不影响其他调用。"""
    last = state["messages"][-1]
    outputs = []
    for call in getattr(last, "tool_calls", []):
        try:
            args = dict(call["args"])
            args["k"] = min(max(int(args.get("k", 3)), 1), 5)
            content = search_jobs.invoke(args)
            # 去掉内部评分标记，并限制每个 chunk 的长度，避免模型整段复述、也控制 token 成本
            content = re.sub(r" \(score=[0-9.]+\)", "", content)
            blocks = []
            for block in content.split("\n\n"):
                if len(block) > MAX_PER_CHUNK_CHARS:
                    block = block[:MAX_PER_CHUNK_CHARS] + "..."
                blocks.append(block)
            content = "\n\n".join(blocks)
            if len(content) > MAX_TOOL_RESULT_CHARS:
                content = content[:MAX_TOOL_RESULT_CHARS] + "\n...（结果已截断）"
        except Exception as exc:  # noqa: BLE001
            logger.warning("tool %s failed: %s", call.get("name"), exc)
            content = f"工具调用失败：{exc}"
        outputs.append(
            ToolMessage(
                content=content,
                tool_call_id=call["id"],
                name=call.get("name", "search_jobs"),
            )
        )
    return {
        "messages": outputs,
        "tool_steps": state.get("tool_steps", 0) + 1,
    }


def should_continue(state: AgentState) -> str:
    """模型要求调工具且未超步数上限时继续，否则结束。"""
    if state.get("tool_steps", 0) >= MAX_TOOL_STEPS:
        return END
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "run_tools"
    return END


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)
    builder.add_node("classify", classify)
    builder.add_node("chat", chat_node)
    builder.add_node("resume_review", resume_review)
    builder.add_node("mock_interview", mock_interview)
    builder.add_node("job_match", job_match)
    builder.add_node("run_tools", run_tools)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify",
        lambda s: s["intent"],
        {
            "chat": "chat",
            "resume_review": "resume_review",
            "mock_interview": "mock_interview",
            "job_match": "job_match",
        },
    )
    for name in ("chat", "resume_review", "mock_interview"):
        builder.add_edge(name, END)
    builder.add_conditional_edges("job_match", should_continue, {"run_tools": "run_tools", END: END})
    builder.add_edge("run_tools", "job_match")

    return builder.compile(checkpointer=checkpointer)
