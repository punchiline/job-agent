"""接口层的数据模型（请求校验 + 响应契约），与 ORM 模型分开。"""

from datetime import datetime

from pydantic import BaseModel, Field


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)


class ConversationOut(BaseModel):
    id: str
    title: str
    created_at: datetime


class MessageOut(BaseModel):
    role: str
    content: str
