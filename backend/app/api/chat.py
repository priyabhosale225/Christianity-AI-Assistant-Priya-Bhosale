import logging
from fastapi import APIRouter
from app.config import settings
from app.models.schemas import ChatRequest, ChatResponse, Citation
from app.core import guardrails, intent_router, retriever as ret_mod, llm, verifier, memory as mem_mod

log = logging.getLogger("app.chat")
router = APIRouter()


def _compute_confidence(retrieved: list[dict]) -> str:
    if not retrieved:
        return "low"
    top = retrieved[0]
    if top.get("method") == "reference_lookup":
        return "high"
    score = top.get("rerank_score")
    if score is None:
        score = top.get("score", 0.0)
    if score >= 1.5:
        return "high"
    if score >= settings.confidence_threshold:
        return "medium"
    return "low"


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    log.info("[Chat] user=%s, denom=%s, msg='%s'", req.session_id, req.denomination, req.message[:80])

    log.info("[Chat] Routing to input guardrails")
    allowed, reason = await guardrails.check_input(req.message)
    if not allowed:
        log.info("[Chat] Request blocked at input: %s", reason)
        refusal = guardrails.REFUSAL_MESSAGES.get(
            reason.split(":")[0],
            "I can't help with that request, but I'd be glad to discuss Christianity, scripture, or faith.",
        )
        return ChatResponse(answer=refusal, blocked=True, block_reason=reason, intent="blocked")

    intent = await intent_router.classify_intent(req.message)

    if intent == "greeting":
        log.info("[Chat] Greeting fast-path response")
        await mem_mod.memory.append(req.session_id, req.message, intent_router.GREETING_RESPONSE)
        return ChatResponse(answer=intent_router.GREETING_RESPONSE, intent="greeting")

    if intent == "image_request":
        log.info("[Chat] Detected image request — redirecting user to /image endpoint flow")
        msg = "It looks like you'd like an image. Please use the image button in the chat to generate Christian-themed images."
        return ChatResponse(answer=msg, intent="image_request")

    log.info("[Chat] Routing to retrieval")
    retrieved = ret_mod.retriever.retrieve(req.message, denomination=req.denomination)
    if not retrieved:
        log.warning("[Chat] No passages retrieved — returning fallback")
        return ChatResponse(
            answer="I couldn't find relevant scripture for that question. Could you rephrase or ask something more specific?",
            intent="question",
            confidence="low",
        )

    confidence = _compute_confidence(retrieved)
    retrieval_method = retrieved[0].get("method", "hybrid")
    log.info("[Chat] Confidence=%s, method=%s", confidence, retrieval_method)

    history = await mem_mod.memory.get_history(req.session_id)
    answer = await llm.generate_answer(req.message, retrieved, history, req.denomination, confidence)

    ok, hallucinated = verifier.verify_citations(answer, retrieved)
    if not ok:
        log.warning("[Chat] Hallucinated citations: %s — regenerating", hallucinated)
        answer = await llm.generate_answer(
            req.message + "\n\nIMPORTANT: cite ONLY verses from the provided context.",
            retrieved, history, req.denomination, confidence,
        )
        ok, hallucinated = verifier.verify_citations(answer, retrieved)
        if not ok:
            log.warning("[Chat] Retry still hallucinated — returning safe fallback")
            answer = "I want to be careful not to misquote scripture. Could you ask in a different way, or be more specific?"

    log.info("[Chat] Routing to output guardrails")
    ok, reason = await guardrails.check_output(answer)
    if not ok:
        log.warning("[Chat] Output blocked: %s", reason)
        return ChatResponse(
            answer="I want to be careful with my response here. Could you ask in a different way?",
            blocked=True, block_reason=reason, intent="question", confidence=confidence,
        )

    citations = []
    seen = set()
    for r in retrieved:
        if r["reference"] in answer or r["book"] in answer:
            if r["reference"] not in seen:
                citations.append(Citation(
                    reference=r["reference"],
                    text=r["text"],
                    translation=r["translation"],
                    score=r.get("rerank_score", r.get("score", 0.0)),
                ))
                seen.add(r["reference"])

    await mem_mod.memory.append(
        req.session_id, req.message, answer,
        citations=[c.model_dump() for c in citations],
    )

    log.info("[Chat] Response complete — %d citations, confidence=%s", len(citations), confidence)
    return ChatResponse(
        answer=answer,
        citations=citations,
        confidence=confidence,
        intent="question",
        retrieval_method=retrieval_method,
    )
    
from fastapi.responses import StreamingResponse
import json

@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Streaming version of /chat — sends text chunks via Server-Sent Events."""
    log.info("[ChatStream] user=%s, denom=%s, msg='%s'", req.session_id, req.denomination, req.message[:80])

    async def event_generator():
        # Stage 1: Input guardrails (not streamed — must complete first)
        allowed, reason = await guardrails.check_input(req.message)
        if not allowed:
            refusal = guardrails.REFUSAL_MESSAGES.get(
                reason.split(":")[0],
                "I can't help with that request, but I'd be glad to discuss Christianity, scripture, or faith.",
            )
            yield f"data: {json.dumps({'type': 'blocked', 'content': refusal, 'reason': reason})}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Stage 2: Intent routing
        intent = await intent_router.classify_intent(req.message)

        if intent == "greeting":
            category = intent_router.detect_greeting_category(req.message)
            if category:
                greeting_text = intent_router.get_greeting_response(category)
                log.info("[ChatStream] Greeting category: %s", category)
            else:
                greeting_text = intent_router.GREETING_RESPONSE
                log.info("[ChatStream] Greeting category: fallback")
            await mem_mod.memory.append(req.session_id, req.message, greeting_text)
            yield f"data: {json.dumps({'type': 'content', 'content': greeting_text})}\n\n"
            yield "data: [DONE]\n\n"
            return

        if intent == "image_request":
            msg = "It looks like you'd like an image. Please use the image button in the chat to generate Christian-themed images."
            yield f"data: {json.dumps({'type': 'content', 'content': msg})}\n\n"
            yield "data: [DONE]\n\n"
            return

        # Stage 3: Retrieval
        retrieved = ret_mod.retriever.retrieve(req.message, denomination=req.denomination)
        if not retrieved:
            fallback = "I couldn't find relevant scripture for that question. Could you rephrase or ask something more specific?"
            yield f"data: {json.dumps({'type': 'content', 'content': fallback})}\n\n"
            yield "data: [DONE]\n\n"
            return

        confidence = _compute_confidence(retrieved)
        retrieval_method = retrieved[0].get("method", "hybrid")

        # Send metadata first (confidence, etc.) so frontend can show indicator immediately
        yield f"data: {json.dumps({'type': 'metadata', 'confidence': confidence, 'retrieval_method': retrieval_method})}\n\n"

        # Stage 4: Stream the LLM response
        history = await mem_mod.memory.get_history(req.session_id)
        full_answer = ""
        async for chunk in llm.generate_answer_stream(
            req.message, retrieved, history, req.denomination, confidence
        ):
            full_answer += chunk
            yield f"data: {json.dumps({'type': 'content', 'content': chunk})}\n\n"

        # Stage 5: Post-processing (after streaming complete) — verify citations, output guardrails
        ok, hallucinated = verifier.verify_citations(full_answer, retrieved)
        if not ok:
            log.warning("[ChatStream] Hallucinated citations: %s", hallucinated)
            # Note: we can't "undo" what we already streamed, so just log it

        ok, reason = await guardrails.check_output(full_answer)
        if not ok:
            log.warning("[ChatStream] Output guardrail flagged: %s", reason)

        # Build citations from what was actually mentioned
        citations = []
        seen = set()
        for r in retrieved:
            if r["reference"] in full_answer or r["book"] in full_answer:
                if r["reference"] not in seen:
                    citations.append({
                        "reference": r["reference"],
                        "text": r["text"],
                        "translation": r["translation"],
                        "score": r.get("rerank_score", r.get("score", 0.0)),
                    })
                    seen.add(r["reference"])

        # Send citations as final chunk
        yield f"data: {json.dumps({'type': 'citations', 'citations': citations})}\n\n"

        # Save to memory
        await mem_mod.memory.append(req.session_id, req.message, full_answer, citations=citations)

        yield "data: [DONE]\n\n"
        log.info("[ChatStream] Stream complete — %d chars, %d citations", len(full_answer), len(citations))

    return StreamingResponse(event_generator(), media_type="text/event-stream")