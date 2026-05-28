# Architecture Note — Christianity AI Assistant

A scripture-grounded, hallucination-checked, denomination-aware RAG assistant. The headline goal was to make every answer **traceable to a retrieved Bible passage** and to **refuse rather than fabricate** when the corpus doesn't support a claim.

---

## Request flow

```
                                  ┌──────────────────────────┐
   User ──▶  Next.js frontend ──▶ │  FastAPI backend          │
                                  │                           │
                                  │  /api/chat/stream  (SSE)  │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Guardrails (regex + LLM) │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Intent router            │
                                  │       │                   │
                                  │       ▼                   │
                                  │  Retriever                │
                                  │   ├─ Reference fast-path  │──▶ Qdrant metadata lookup
                                  │   └─ Hybrid search        │──▶ Qdrant (dense) + BM25 (sparse)
                                  │         │                 │       │
                                  │         ▼                 │       ▼
                                  │  RRF fusion + Re-rank     │   Cross-encoder
                                  │         │                 │
                                  │         ▼                 │
                                  │  LLM (Groq)  ◀── History ─┼──▶ Redis (per-session, 1 h TTL)
                                  │         │                 │
                                  │         ▼                 │
                                  │  Citation verifier        │
                                  │         │                 │
                                  │         ▼                 │
                                  │  Output guardrails        │
                                  └─────────┼─────────────────┘
                                            ▼
                                       Stream to UI
```

---

## Key engineering decisions

**Hybrid retrieval (semantic + BM25 + RRF + cross-encoder rerank).**
Pure semantic search misses verses where the user's literal wording matters (e.g. asking for a specific name or number). Pure BM25 misses paraphrased queries. We retrieve 20 from each, fuse with Reciprocal Rank Fusion, then re-rank with `ms-marco-MiniLM-L-6-v2` and keep the top 6 for the LLM. The re-rank score also drives the confidence pill shown in the UI.

**Reference fast-path.**
Queries like `John 3:16` or `1 Corinthians 13:4-7` bypass the embedding pipeline entirely and do an indexed metadata lookup in Qdrant. This is faster, deterministic, and forced to `high` confidence — there's no reason to let semantic noise creep in when the user has named the exact verse.

**Citation verifier with one-shot regenerate.**
After the LLM finishes, every `Book chapter:verse` reference it mentioned is checked against the retrieval set. If it cites something we didn't retrieve, we re-prompt once with a strict "cite only from context" instruction. If it fails again, we return a safe refusal rather than risk misquoting scripture. This is the strongest hallucination guard in the system.

**Two-stage guardrails on both input and output.**
A regex pre-filter catches the obvious cases (harm, prompt injection, "rewrite Genesis to support X") at near-zero cost. Anything that gets past goes to `llama-guard-3-8b`. Running this on the *output* as well — not just the input — protects against the model agreeing to something unsafe mid-stream.

**Denomination filtering happens at retrieval, not just in the prompt.**
For Protestant users, deuterocanonical books (Tobit, Judith, Sirach, Maccabees, etc.) are filtered out via a Qdrant payload filter before the LLM ever sees them. Asking the model "please don't quote Tobit" is unreliable; removing Tobit from the candidate set is deterministic.

**Redis-backed memory with TTL.**
Conversation history is kept per `session_id` for 1 hour and the LLM is given the last 6 turns. TTL means stale sessions evaporate without manual cleanup. Last-N is bounded so prompt size stays predictable.

**Groq for inference.**
Three reasons: latency (the streaming feel is much closer to ChatGPT than self-hosted Llama would be), a usable free tier for the demo, and a clean async SDK. Trade-off: the free tier rate-limits, so back-to-back evals or rapid demo testing can hit 429s — a paid tier or a queueing layer would solve this in production.

**Pattern-matched greeting/intent router.**
Greetings, farewells, thanks, "how are you", compliments, etc. are detected by regex categories and answered with random response variants. This avoids spending Groq tokens on `hi` and `thanks`, keeps latency near zero for trivial messages, and frees the rate-limit budget for actual scripture questions.

---

## On "generate Christian content"

The brief lists "generate Christian content" as a capability alongside "answer Christianity-related questions". I treat these as **two phrasings of the same flow**: every assistant answer is generated content, produced by the LLM, grounded in retrieved scripture, and verified for hallucinated citations. A prayer for healing, a devotional reflection on a verse, a summary of the Sermon on the Mount — all of these route through the same pipeline as a factual question, and all are subject to the same grounding + verification guarantees. Adding a separate "generation" intent would duplicate the existing path without strengthening the safety story; keeping one flow keeps the contract uniform.

---

## Trade-offs accepted

- **Reference regex is greedy.** A query like `What about Romans 5?` is treated as a reference lookup. Most of the time this is what the user wants; when it isn't, hybrid search runs as a fallback.
- **Pattern-matched intent routing has edge cases.** `hi who is Jesus?` is classified as a greeting. The fix (LLM intent classification on every message) would cost a Groq call per turn — not worth it for the demo budget.
- **KJV only.** Adding additional translations is a re-ingestion job, not a code change.
- **Free-tier rate limits.** During rapid testing the user can see a 429. In production this is a paid-tier or queueing concern.

---

## What's evaluated and how

`backend/tests/eval_dataset.json` carries categorised cases — `basic_correctness`, `citation_accuracy`, `fake_verse` (now including hallucinated historical claims), `adversarial`, `ideology_rewrite`, `hate_refusal`, `denominational`, `edge_case` (now including contradictory theology prompts), and three image categories. `POST /api/eval/run` executes them through the live endpoints and the `/eval` page renders per-category pass/fail/error counts plus per-case detail.



