import json
import logging
from typing import Any
import redis.asyncio as redis
from app.config import settings

log = logging.getLogger("app.memory")


class ConversationMemory:
    def __init__(self) -> None:
        self.client: redis.Redis | None = None

    async def connect(self) -> None:
        self.client = redis.from_url(settings.redis_url, decode_responses=True)
        await self.client.ping()
        log.info("[Memory] Connected to Redis at %s", settings.redis_url)
        
    
    async def close(self) -> None:
        if self.client:
            await self.client.aclose()
            log.info("[Memory] Redis connection closed")

    def _key(self, session_id: str) -> str:
        return f"conversation:{session_id}"

    async def get_history(self, session_id: str, last_n: int = 6) -> list[dict[str, Any]]:
        assert self.client
        raw = await self.client.get(self._key(session_id))
        if not raw:
            log.info("[Memory] No prior history for session=%s", session_id)
            return []
        history = json.loads(raw)
        log.info("[Memory] Loaded %d turns for session=%s", len(history), session_id)
        return history[-last_n:]

    async def append(self, session_id: str, user_msg: str, assistant_msg: str, citations: list[dict] | None = None) -> None:
        assert self.client
        key = self._key(session_id)
        raw = await self.client.get(key)
        history = json.loads(raw) if raw else []
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg, "citations": citations or []})
        await self.client.setex(key, settings.redis_ttl_seconds, json.dumps(history))
        log.info("[Memory] Saved turn for session=%s (total=%d, ttl=%ds)", session_id, len(history), settings.redis_ttl_seconds)


memory = ConversationMemory()