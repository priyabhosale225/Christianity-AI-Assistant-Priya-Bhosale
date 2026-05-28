import logging
import random
import re
from groq import AsyncGroq
from app.config import settings
from app.prompts.templates import INTENT_CLASSIFIER_SYSTEM

log = logging.getLogger("app.intent")

_client = AsyncGroq(api_key=settings.groq_api_key)


# ============================================================
# GREETING SUBCATEGORIES — each with patterns + response variants
# ============================================================

GREETING_CATEGORIES: dict[str, dict] = {
    "morning": {
        "patterns": [r"\bgood\s*morning\b", r"\bmorning\b(?!\s*star)", r"\bgm\b"],
        "responses": [
            "Good morning! May your day be filled with peace. How can I help you today?",
            "Good morning! Hope your day is off to a blessed start. What's on your mind?",
            "Good morning to you! What would you like to explore today?",
        ],
    },
    "afternoon": {
        "patterns": [r"\bgood\s*afternoon\b", r"\bafternoon\b"],
        "responses": [
            "Good afternoon! How can I help you today?",
            "Good afternoon! Hope your day is going well. What's on your mind?",
            "Good afternoon to you! What would you like to discuss?",
        ],
    },
    "evening": {
        "patterns": [r"\bgood\s*evening\b", r"\bevening\b"],
        "responses": [
            "Good evening! How can I help you tonight?",
            "Good evening! What would you like to explore?",
            "Good evening! Hope your day was blessed. What's on your mind?",
        ],
    },
    "night": {
        "patterns": [r"\bgood\s*night\b", r"\bgoodnight\b", r"\bgn\b"],
        "responses": [
            "Good night! Wishing you peaceful rest. Feel free to return anytime.",
            "Good night! May your sleep be filled with peace. Come back whenever you'd like.",
            "Good night! Rest well — I'll be here when you return.",
        ],
    },
    "how_are_you": {
        "patterns": [
            r"\bhow\s+are\s+you\b",
            r"\bhow'?s\s+it\s+going\b",
            r"\bhow\s+are\s+you\s+doing\b",
            r"\bhow\s+have\s+you\s+been\b",
            r"\bwhat'?s\s+up\b",
            r"\bwhat'?s\s+new\b",
            r"\bhow\s+do\s+you\s+do\b",
        ],
        "responses": [
            "I'm doing well, thank you for asking! How can I help you today?",
            "I'm here and ready to help! What would you like to explore?",
            "All is well, thank you! What's on your mind?",
        ],
    },
    "thanks": {
        "patterns": [
            r"\bthank\s*you\b",
            r"\bthanks\b",
            r"\bthx\b",
            r"\bty\b",
            r"\bappreciate\s+(it|that|you)\b",
            r"\bgrateful\b",
        ],
        "responses": [
            "You're very welcome! Is there anything else you'd like to explore?",
            "You're most welcome. Feel free to ask another question anytime.",
            "My pleasure! Let me know if you'd like to discuss anything else.",
        ],
    },
    "farewell": {
        "patterns": [
            r"\bgood\s*bye\b",
            r"\bgoodbye\b",
            r"\bbye\b",
            r"\bsee\s+you\b",
            r"\bsee\s+ya\b",
            r"\bcya\b",
            r"\blater\b",
            r"\btake\s+care\b",
            r"\bfarewell\b",
        ],
        "responses": [
            "Goodbye! May God bless your day. Come back anytime.",
            "Farewell! Wishing you peace. I'll be here whenever you'd like to talk again.",
            "See you next time! Take care and walk in peace.",
        ],
    },
    "compliment": {
        "patterns": [
            r"\byou'?re\s+(helpful|smart|amazing|great|good|awesome|nice)\b",
            r"\bgood\s+job\b",
            r"\bnice\s+(answer|response|reply)\b",
            r"\bgreat\s+(answer|response|reply)\b",
            r"\bwell\s+done\b",
        ],
        "responses": [
            "Thank you! All the wisdom comes from scripture itself — I'm just here to help you find it. What else would you like to explore?",
            "That's kind of you to say! The credit belongs to the scripture. What else can I help with?",
            "Thank you, I appreciate that! Is there anything else you'd like to discuss?",
        ],
    },
    "affirmation": {
        "patterns": [
            r"^\s*(ok|okay|alright|sure|fine|cool|nice|got\s+it|understood|makes\s+sense|i\s+see)\s*[!.?]*\s*$",
            r"^\s*(yeah|yep|yes|yup|right|exactly)\s*[!.?]*\s*$",
        ],
        "responses": [
            "Got it! Let me know if you have any other questions.",
            "Glad to help! Feel free to ask anything else.",
            "Wonderful! I'm here whenever you have another question.",
        ],
    },
    "general_hello": {
        "patterns": [
            r"\bhi\b",
            r"\bhello\b",
            r"\bhey\b",
            r"\byo\b",
            r"\bhowdy\b",
            r"\bgreetings\b",
            r"\bsalutations\b",
            r"\bhola\b",
            r"\bhi\s+there\b",
            r"\bhello\s+there\b",
        ],
        "responses": [
            "Hi! How can I help you explore Christianity or scripture today?",
            "Hello! What would you like to discuss — scripture, theology, or perhaps a Bible question?",
            "Hi! What's on your mind today?",
            "Hello! What can I help you today?",
        ],
    },
}


# Order matters: more specific categories first, generic "hi/hello" last.
_CATEGORY_PRIORITY = [
    "morning", "afternoon", "evening", "night",
    "how_are_you",
    "thanks",
    "compliment",
    "farewell",
    "affirmation",
    "general_hello",
]


def detect_greeting_category(message: str) -> str | None:
    """Return the matching greeting category name, or None if not a greeting."""
    lower = message.lower().strip()
    for category in _CATEGORY_PRIORITY:
        for pattern in GREETING_CATEGORIES[category]["patterns"]:
            if re.search(pattern, lower):
                return category
    return None


def get_greeting_response(category: str) -> str:
    """Return a random response variant for the given category."""
    if category in GREETING_CATEGORIES:
        return random.choice(GREETING_CATEGORIES[category]["responses"])
    return GREETING_RESPONSE


# ============================================================
# IMAGE REQUEST DETECTION (unchanged)
# ============================================================

IMAGE_KEYWORDS = re.compile(
    r"\b(generate|create|draw|show|make|paint)\s+(me\s+)?(an?\s+)?(image|picture|painting|illustration|art|drawing)|"
    r"\bvisualize\b|\bdepict\b",
    re.IGNORECASE,
)


# ============================================================
# MAIN CLASSIFIER
# ============================================================

async def classify_intent(message: str) -> str:
    if detect_greeting_category(message):
        log.info("[IntentRouter] Fast-matched greeting")
        return "greeting"
    if IMAGE_KEYWORDS.search(message):
        log.info("[IntentRouter] Fast-matched image request")
        return "image_request"

    try:
        resp = await _client.chat.completions.create(
            model=settings.llm_model_small,
            messages=[{"role": "user", "content": INTENT_CLASSIFIER_SYSTEM.format(message=message)}],
            max_tokens=10,
            temperature=0,
        )
        intent = resp.choices[0].message.content.strip().lower().split()[0]
        if intent not in {"greeting", "image_request", "question"}:
            intent = "question"
        log.info("[IntentRouter] LLM classified: %s", intent)
        return intent
    except Exception as e:
        log.error("[IntentRouter] Classification failed, defaulting to question: %s", e)
        return "question"


GREETING_RESPONSE = (
    "Hello! I'm a Christianity-focused assistant. I can help you explore the Bible, "
    "discuss theology, answer questions about Christian faith and practice, and even "
    "generate Christian-themed images. What would you like to talk about today?"
)
