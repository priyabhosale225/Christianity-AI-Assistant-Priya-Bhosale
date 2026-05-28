import asyncio
import logging
import re
import urllib.parse
import httpx
from groq import AsyncGroq
from app.config import settings

log = logging.getLogger("app.image")

_client = AsyncGroq(api_key=settings.groq_api_key)


INAPPROPRIATE_DESCRIPTORS = [
    "sexy", "seductive", "naked", "nude", "erotic", "explicit",
    "violent", "gory", "bloody", "graphic violence", "torture",
    "demonic", "satanic", "evil-looking",
]

ORTHODOX_RESTRICTED = [
    "god the father", "the father in heaven", "depiction of the father",
]


def filter_image_prompt(prompt: str, denomination: str) -> tuple[bool, str | None]:
    """Apply theological + safety filters to image prompts."""
    lower = prompt.lower()

    for desc in INAPPROPRIATE_DESCRIPTORS:
        if desc in lower:
            log.warning("[Image] BLOCKED inappropriate descriptor: '%s'", desc)
            return False, f"inappropriate_descriptor:{desc}"

    if denomination == "orthodox":
        for term in ORTHODOX_RESTRICTED:
            if term in lower:
                log.warning("[Image] Orthodox restriction triggered: '%s'", term)
                return False, "orthodox_iconography_restriction"

    return True, None


ENRICHMENT_PROMPT = """Convert this into a SHORT, peaceful visual description for an image generator. Maximum 25 words.

Request: {prompt}

Rules:
- Output ONLY the description, no quotes, no preamble, no explanation
- Maximum 25 words / 150 characters
- Use peaceful, artistic language (NOT dramatic or violent)
- Always include art style: "Renaissance painting" or "classical religious art"
- Avoid words like: soldiers, violent, engulfed, dramatic, dying, blood

Description:"""


async def enrich_prompt(prompt: str) -> str:
    """Enrich the prompt unless it's already short and clear."""
    # Skip enrichment for very short, simple prompts — they work fine as-is
    if len(prompt.strip()) < 15:
        simple = f"{prompt}, Renaissance religious art style, soft lighting, peaceful, detailed"
        log.info("[Image] Short prompt — using simple style suffix: '%s'", simple[:100])
        return simple

    log.info("[Image] Enriching prompt with %s", settings.llm_model_small)
    try:
        response = await _client.chat.completions.create(
            model=settings.llm_model_small,
            messages=[{"role": "user", "content": ENRICHMENT_PROMPT.format(prompt=prompt)}],
            temperature=0.3,
            max_tokens=60,
        )
        enriched = response.choices[0].message.content.strip()
        enriched = enriched.strip('"\'`')
        enriched = re.sub(r'^["\']+|["\']+$', '', enriched)

        if len(enriched) > 200:
            enriched = enriched[:200].rsplit(' ', 1)[0]

        log.info("[Image] Enriched prompt (%d chars): '%s'", len(enriched), enriched[:100])
        return enriched
    except Exception as e:
        log.error("[Image] Enrichment failed, using original: %s", e)
        return prompt


def build_pollinations_url(prompt: str, model: str = "flux") -> str:
    """Build a properly-encoded Pollinations.ai URL."""
    cleaned = prompt.replace('"', '').replace("'", "").strip()
    encoded = urllib.parse.quote(cleaned, safe='')

    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=512&height=512&nologo=true&model={model}"
    )

    log.info("[Image] Built URL (model=%s, length=%d)", model, len(url))
    return url


async def _try_prewarm(url: str, timeout: float = 60.0) -> tuple[bool, int]:
    """Try to pre-warm a single URL. Returns (success, status_code)."""
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(url)
            content_type = response.headers.get("content-type", "")
            if response.status_code == 200 and "image" in content_type:
                size_kb = len(response.content) // 1024
                log.info("[Image] Pre-warm successful (status=200, size=%dKB)", size_kb)
                return True, 200
            log.warning("[Image] Pre-warm returned status=%d, content-type=%s",
                        response.status_code, content_type)
            return False, response.status_code
    except httpx.TimeoutException:
        log.warning("[Image] Pre-warm timed out after %ds", int(timeout))
        return False, 0
    except Exception as e:
        log.warning("[Image] Pre-warm exception: %s", e)
        return False, 0


async def _prewarm_with_retry(initial_url: str, enriched_prompt: str) -> str:
    """Try multiple strategies to get a working image URL — optimized for speed."""
    # Strategy 1: Try flux with short timeout (most users get this)
    log.info("[Image] Pre-warm attempt 1: flux model (25s timeout)")
    success, status = await _try_prewarm(initial_url, timeout=25.0)
    if success:
        return initial_url

    # Strategy 2: Immediately switch to turbo model — it's much faster
    log.info("[Image] Flux too slow/failed (status=%d), trying turbo model", status)
    turbo_url = build_pollinations_url(enriched_prompt, model="turbo")
    success, status = await _try_prewarm(turbo_url, timeout=20.0)
    if success:
        return turbo_url

    # Strategy 3: One more flux retry as last resort
    log.info("[Image] Turbo failed (status=%d), retrying flux once more", status)
    success, status = await _try_prewarm(initial_url, timeout=30.0)
    if success:
        return initial_url

    # All failed — return the URL anyway, frontend will keep trying to load it
    log.warning("[Image] All pre-warm attempts failed — frontend will continue retry")
    return initial_url

async def generate_image(prompt: str, denomination: str) -> tuple[str | None, str | None, str | None]:
    """Generate image. Returns (image_url, enriched_prompt, block_reason)."""
    ok, reason = filter_image_prompt(prompt, denomination)
    if not ok:
        return None, None, reason

    enriched = await enrich_prompt(prompt)
    initial_url = build_pollinations_url(enriched)

    # Pre-warm with retry and fallback
    final_url = await _prewarm_with_retry(initial_url, enriched)

    return final_url, enriched, None