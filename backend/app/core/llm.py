import logging
from typing import Any
from groq import AsyncGroq
from app.config import settings
from app.prompts.templates import SYSTEM_PROMPT, DENOMINATION_HINTS, CONFIDENCE_HINTS

log = logging.getLogger("app.llm")

_client = AsyncGroq(api_key=settings.groq_api_key)


def _format_context(retrieved: list[dict[str, Any]]) -> str:
    lines = []
    for r in retrieved:
        lines.append(f"[{r['reference']} - {r['translation']}] {r['text']}")
    return "\n".join(lines)


def _format_history(history: list[dict[str, Any]]) -> str:
    if not history:
        return "(no prior conversation)"
    lines = []
    for turn in history:
        role = "User" if turn["role"] == "user" else "Assistant"
        lines.append(f"{role}: {turn['content']}")
    return "\n".join(lines)


async def generate_answer(
    user_message: str,
    retrieved: list[dict[str, Any]],
    history: list[dict[str, Any]],
    denomination: str,
    confidence: str = "high",
) -> str:
    context = _format_context(retrieved)
    hist = _format_history(history)
    hint = DENOMINATION_HINTS.get(denomination, DENOMINATION_HINTS["non-denominational"])
    confidence_hint = CONFIDENCE_HINTS.get(confidence, CONFIDENCE_HINTS["high"])

    system = SYSTEM_PROMPT.format(
        denomination_hint=hint,
        confidence_hint=confidence_hint,
        context=context,
        history=hist,
    )

    log.info("[LLM] Calling %s (context=%d passages, history=%d turns, confidence=%s)",
             settings.llm_model, len(retrieved), len(history), confidence)

    resp = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=600,
    )
    answer = resp.choices[0].message.content.strip()
    log.info("[LLM] Generated %d chars (tokens: prompt=%d, completion=%d)",
             len(answer), resp.usage.prompt_tokens, resp.usage.completion_tokens)
    return answer

from typing import AsyncIterator

async def generate_answer_stream(
    user_message: str,
    retrieved: list[dict[str, Any]],
    history: list[dict[str, Any]],
    denomination: str,
    confidence: str = "high",
) -> AsyncIterator[str]:
    """Stream the LLM answer chunk by chunk."""
    context = _format_context(retrieved)
    hist = _format_history(history)
    hint = DENOMINATION_HINTS.get(denomination, DENOMINATION_HINTS["non-denominational"])
    confidence_hint = CONFIDENCE_HINTS.get(confidence, CONFIDENCE_HINTS["high"])

    system = SYSTEM_PROMPT.format(
        denomination_hint=hint,
        confidence_hint=confidence_hint,
        context=context,
        history=hist,
    )

    log.info("[LLM] Streaming with %s (context=%d passages, history=%d turns, confidence=%s)",
             settings.llm_model, len(retrieved), len(history), confidence)

    # Set stream=True to enable token-by-token streaming
    stream = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,
        max_tokens=600,
        stream=True,
    )

    chunk_count = 0
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            chunk_count += 1
            yield delta

    log.info("[LLM] Stream complete (%d chunks)", chunk_count)