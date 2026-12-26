from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: str  # classify 节点产出: chat | resume_review | mock_interview | job_match
    tool_steps: int  # 本轮已执行的工具调用轮数，防止死循环
