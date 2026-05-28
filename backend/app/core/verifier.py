import logging
import re
from typing import Any

log = logging.getLogger("app.verifier")


# Match references like "John 3:16", "1 Corinthians 13:4-7", "(Matthew 5:3)"
REFERENCE_REGEX = re.compile(
    r"\b((?:\d\s)?[A-Z][a-zA-Z]+)\s+(\d+):(\d+)(?:-(\d+))?\b"
)


def extract_references(text: str) -> list[tuple[str, int, int]]:
    found = []
    for m in REFERENCE_REGEX.finditer(text):
        book, chapter, verse = m.group(1).strip(), int(m.group(2)), int(m.group(3))
        found.append((book, chapter, verse))
    return found


def verify_citations(answer: str, retrieved: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Check that every cited reference in the answer was retrieved from Qdrant."""
    cited = extract_references(answer)
    if not cited:
        log.info("[Verifier] No citations to verify")
        return True, []

    retrieved_refs = {(r["book"], r["chapter"]) for r in retrieved}
    hallucinated = []

    for book, chapter, verse in cited:
        # We accept if the same book+chapter was in retrieval (verse range is flexible)
        found = any(
            book.lower() in rb.lower() or rb.lower() in book.lower()
            for rb, rc in retrieved_refs if rc == chapter
        )
        if not found:
            hallucinated.append(f"{book} {chapter}:{verse}")

    if hallucinated:
        log.warning("[Verifier] Hallucinated citations detected: %s", hallucinated)
        return False, hallucinated

    log.info("[Verifier] All %d citations verified against retrieved context", len(cited))
    return True, []