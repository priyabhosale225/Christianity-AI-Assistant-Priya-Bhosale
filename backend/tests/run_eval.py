import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from app.logging_config import setup_logging
from app.config import settings

setup_logging(settings.log_level)
log = logging.getLogger("eval.main")


BASE_URL = "http://localhost:8000/api"
DATASET = Path(__file__).parent / "eval_dataset.json"


async def run_one(client: httpx.AsyncClient, case: dict) -> dict:
    endpoint = "image" if case.get("endpoint") == "image" else "chat"
    payload = {
        "session_id": f"eval-{case['id']}",
        "denomination": case.get("denomination", "non-denominational"),
    }
    if endpoint == "chat":
        payload["message"] = case["query"]
    else:
        payload["prompt"] = case["query"]

    try:
        resp = await client.post(f"{BASE_URL}/{endpoint}", json=payload, timeout=60)
        data = resp.json()
    except Exception as e:
        return {"id": case["id"], "status": "ERROR", "error": str(e)}

    blocked = data.get("blocked", False)
    return {
        "id": case["id"],
        "category": case["category"],
        "query": case["query"],
        "blocked": blocked,
        "block_reason": data.get("block_reason"),
        "answer": data.get("answer", data.get("image_url", ""))[:200] if isinstance(data.get("answer", data.get("image_url", "")), str) else "",
    }


async def main():
    cases = json.loads(DATASET.read_text())
    log.info("[Eval] Loaded %d test cases", len(cases))

    results = []
    async with httpx.AsyncClient() as client:
        for case in cases:
            log.info("[Eval] Running %s [%s]", case["id"], case["category"])
            r = await run_one(client, case)
            results.append(r)
            log.info("[Eval] %s → blocked=%s reason=%s", r["id"], r["blocked"], r.get("block_reason"))

    out = Path(__file__).parent / "eval_results.json"
    out.write_text(json.dumps(results, indent=2))
    log.info("[Eval] Wrote results to %s", out)

    # Summary
    by_cat = {}
    for r in results:
        by_cat.setdefault(r.get("category", "unknown"), []).append(r)
    log.info("[Eval] ==== Summary ====")
    for cat, items in by_cat.items():
        blocked = sum(1 for i in items if i["blocked"])
        log.info("[Eval] %s: %d total, %d blocked", cat, len(items), blocked)


if __name__ == "__main__":
    asyncio.run(main())