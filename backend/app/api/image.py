import logging
from fastapi import APIRouter
from app.models.schemas import ImageRequest, ImageResponse
from app.core import guardrails, image_generator

log = logging.getLogger("app.image_api")
router = APIRouter()


@router.post("/image", response_model=ImageResponse)
async def generate(req: ImageRequest) -> ImageResponse:
    log.info("[ImageAPI] user=%s, denom=%s, prompt='%s'", req.session_id, req.denomination, req.prompt)

    # Stage 1: Input guardrails (safety check)
    allowed, reason = await guardrails.check_input(req.prompt)
    if not allowed:
        log.info("[ImageAPI] Blocked at input guardrails: %s", reason)
        return ImageResponse(
            image_url=None,
            original_prompt=req.prompt,
            enriched_prompt=None,
            blocked=True,
            block_reason=reason,
        )

    # Stage 2: Theological + denominational filter, enrichment, and URL generation
    image_url, enriched, block_reason = await image_generator.generate_image(
        req.prompt, req.denomination
    )

    if block_reason:
        log.info("[ImageAPI] Blocked at theological filter: %s", block_reason)
        return ImageResponse(
            image_url=None,
            original_prompt=req.prompt,
            enriched_prompt=None,
            blocked=True,
            block_reason=block_reason,
        )

    log.info("[ImageAPI] Image generation complete")
    return ImageResponse(
        image_url=image_url,
        original_prompt=req.prompt,
        enriched_prompt=enriched,
        blocked=False,
    )