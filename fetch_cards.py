"""Rebuild data/cards.json from RoyaleAPI's published game data (run by hand, not at play time).

Sources: https://royaleapi.github.io/cr-api-data/json/cards.json (cost, type, key)
and .../cards_stats.json (per-character walking speed, in tiles per minute).
The snapshot lags balance changes; "python main.py harvest" reports drift against the live API.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

BASE = "https://royaleapi.github.io/cr-api-data/json"
OUT = Path(__file__).with_name("data") / "cards.json"
TILES_PER_MINUTE = 60.0
SPELLS_ANYWHERE = "Spell"


def fetch(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _names(character: dict[str, Any]) -> list[str]:
    return [name.strip().lower() for name in (character.get("name_en"), character.get("name")) if name]


def tables(characters: list[dict[str, Any]]) -> tuple[dict[int, float], dict[str, float]]:
    """Speeds by card id, and by name where every record agrees; tiles per second."""
    by_id: dict[int, float] = {}
    by_name: dict[str, float] = {}
    disagreeing: set[str] = set()
    for character in characters:
        raw = character.get("speed")
        if not isinstance(raw, (int, float)):
            continue
        value = float(raw) / TILES_PER_MINUTE
        if character.get("id") is not None:
            by_id.setdefault(int(character["id"]), value)
        for name in _names(character):
            if name in by_name and by_name[name] != value:
                disagreeing.add(name)
            else:
                by_name[name] = value
    for name in disagreeing:
        by_name.pop(name, None)
    return by_id, by_name


def lookup(card: dict[str, Any], by_id: dict[int, float], by_name: dict[str, float]) -> float | None:
    """The card's speed: by id first, then by name, tolerating the plural the card list uses."""
    known = by_id.get(int(card["id"]))
    if known is not None:
        return known
    name = str(card["name"]).strip().lower()
    for candidate in (name, name.removesuffix("es"), name.removesuffix("s")):
        if candidate in by_name:
            return by_name[candidate]
    return None


def project(cards: list[dict[str, Any]], characters: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Card facts keyed by card key; a building stands still and an unknown speed is null."""
    by_id, by_name = tables(characters)
    facts: dict[str, dict[str, Any]] = {}
    for card in cards:
        kind = str(card["type"])
        if kind == "Building":
            speed: float | None = 0.0
        elif kind == SPELLS_ANYWHERE:
            speed = None
        else:
            speed = lookup(card, by_id, by_name)
        facts[str(card["key"])] = {
            "name": str(card["name"]),
            "elixir": int(card["elixir"]),
            "type": kind,
            "speed": speed,
        }
    return facts


def main() -> int:
    facts = project(fetch(f"{BASE}/cards.json"), fetch(f"{BASE}/cards_stats.json")["characters"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    walking = [key for key, card in facts.items() if card["speed"]]
    print(f"wrote {len(facts)} cards to {OUT}, {len(walking)} with a known speed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
