from typing import Literal, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str
    session_id: str
    denomination: Literal["catholic", "protestant", "orthodox", "non-denominational"] = "non-denominational"


class Citation(BaseModel):
    reference: str
    text: str
    translation: str = "KJV"
    score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "high"
    blocked: bool = False
    block_reason: Optional[str] = None
    intent: str = "question"
    retrieval_method: str = "hybrid"


class ImageRequest(BaseModel):
    prompt: str
    session_id: str
    denomination: Literal["catholic", "protestant", "orthodox", "non-denominational"] = "non-denominational"


class ImageResponse(BaseModel):
    image_url: Optional[str] = None
    original_prompt: str
    enriched_prompt: Optional[str] = None
    blocked: bool = False
    block_reason: Optional[str] = None