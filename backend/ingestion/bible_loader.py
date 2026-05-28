import json
import logging
from pathlib import Path
from typing import Iterator

log = logging.getLogger("ingest.loader")


DEUTEROCANONICAL = {"Tobit", "Judith", "Wisdom", "Sirach", "Baruch", "1 Maccabees", "2 Maccabees"}


def load_kjv(path: Path) -> Iterator[dict]:
    """
    Loads the thiagobodruk/bible en_kjv.json format:
    [
      {
        "abbrev": "gn",
        "name": "Genesis",
        "chapters": [
          ["verse 1 text", "verse 2 text", ...],
          ...
        ]
      },
      ...
    ]
    """
    log.info("[Loader] Loading Bible from %s", path)
    with open(path, encoding="utf-8-sig") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a JSON array of book objects")

    total_books = 0
    total_verses = 0
    for book in data:
        name = book.get("name", "Unknown")
        chapters = book.get("chapters", [])
        total_books += 1
        for ch_idx, chapter_verses in enumerate(chapters):
            chapter_num = ch_idx + 1
            for v_idx, verse_text in enumerate(chapter_verses):
                total_verses += 1
                yield {
                    "book": name,
                    "chapter": chapter_num,
                    "verse": v_idx + 1,
                    "text": verse_text.strip(),
                }
    log.info("[Loader] Loaded %d books, %d total verses", total_books, total_verses)


def group_into_passages(verses: list[dict], window: int = 4) -> list[dict]:
    """Group consecutive verses into passages of `window` size, broken by chapter."""
    passages = []
    current = []
    last_book = None
    last_chapter = None

    for v in verses:
        if v["book"] != last_book or v["chapter"] != last_chapter or len(current) >= window:
            if current:
                passages.append(_make_passage(current))
            current = []
        current.append(v)
        last_book = v["book"]
        last_chapter = v["chapter"]

    if current:
        passages.append(_make_passage(current))

    log.info("[Loader] Grouped %d verses into %d passages", len(verses), len(passages))
    return passages


def _make_passage(verses: list[dict]) -> dict:
    book = verses[0]["book"]
    chapter = verses[0]["chapter"]
    v_start = verses[0]["verse"]
    v_end = verses[-1]["verse"]
    text = " ".join(f"{v['verse']} {v['text']}" for v in verses)
    ref = f"{book} {chapter}:{v_start}" if v_start == v_end else f"{book} {chapter}:{v_start}-{v_end}"
    return {
        "book": book,
        "chapter": chapter,
        "verse_start": v_start,
        "verse_end": v_end,
        "reference": ref,
        "text": text,
        "translation": "KJV",
        "deuterocanonical": book in DEUTEROCANONICAL,
    }