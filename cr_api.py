"""Official Clash Royale API: a cost cross-check and a battle-log harvest for the write-up."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from cards import CardData

BASE = "https://api.clashroyale.com/v1"
Transport = Callable[[str], object]


@dataclass(frozen=True, slots=True)
class Api:
    """One authenticated reader. Tests swap ``transport`` for a table of fixtures."""

    transport: Transport

    def get(self, path: str) -> object:
        return self.transport(path)


def http_transport(token: str) -> Transport:
    """The real network call; the token never leaves the Authorization header."""

    def get(path: str) -> object:
        request = urllib.request.Request(
            f"{BASE}{path}", headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    return get


def _items(payload: object) -> list[dict[str, object]]:
    if not isinstance(payload, dict):
        raise ValueError(f"expected an object, got {type(payload).__name__}")
    items = payload.get("items")
    if not isinstance(items, list):
        raise ValueError("expected an items list")
    return [item for item in items if isinstance(item, dict)]


def _tag(payload: object) -> str:
    return urllib.parse.quote(str(payload), safe="")


def card_costs(api: Api) -> dict[str, int]:
    """Official elixir cost per card name."""
    costs: dict[str, int] = {}
    for item in _items(api.get("/cards")):
        name, cost = item.get("name"), item.get("elixirCost")
        if isinstance(name, str) and isinstance(cost, int):
            costs[name] = cost
    return costs


def cost_mismatches(api_costs: Mapping[str, int], table: Mapping[str, CardData]) -> tuple[str, ...]:
    """Vendored costs that disagree with the official ones, in plain words."""
    return tuple(
        f"{card.name}: vendored {card.elixir}, official {api_costs[card.name]}"
        for card in table.values()
        if card.name in api_costs and api_costs[card.name] != card.elixir
    )


def clan_tags(api: Api, name: str, limit: int = 1) -> tuple[str, ...]:
    query = urllib.parse.urlencode({"name": name, "limit": limit})
    return tuple(str(item["tag"]) for item in _items(api.get(f"/clans?{query}")) if "tag" in item)


def member_tags(api: Api, clan_tag: str) -> tuple[str, ...]:
    """Every member of a clan, which is how real players are found now that rankings are gone."""
    return tuple(str(item["tag"]) for item in _items(api.get(f"/clans/{_tag(clan_tag)}/members?limit=50")) if "tag" in item)


def _deck(side: Mapping[str, object]) -> tuple[str, ...]:
    cards = side.get("cards")
    if not isinstance(cards, list):
        return ()
    names = [str(card["name"]) for card in cards if isinstance(card, dict) and "name" in card]
    return tuple(sorted(names))


def decks(api: Api, player_tag: str) -> tuple[tuple[str, ...], ...]:
    """Both sides of every battle in one player's log, each deck sorted by card name."""
    payload = api.get(f"/players/{_tag(player_tag)}/battlelog")
    if not isinstance(payload, list):
        return ()
    found: list[tuple[str, ...]] = []
    for battle in payload:
        if not isinstance(battle, dict):
            continue
        for side in ("team", "opponent"):
            sides = battle.get(side)
            if isinstance(sides, list) and sides and isinstance(sides[0], dict):
                found.append(_deck(sides[0]))
    return tuple(deck for deck in found if len(deck) == 8)


@dataclass(frozen=True, slots=True)
class Harvest:
    """Decks seen in real battles; two decks per battle, so games is halved."""

    games: int
    decks: tuple[tuple[str, ...], ...]

    def deck_counts(self) -> tuple[tuple[tuple[str, ...], int], ...]:
        return tuple(Counter(self.decks).most_common())

    def card_counts(self) -> dict[str, int]:
        return dict(Counter(name for deck in self.decks for name in deck).most_common())

    def decks_equal_to(self, wanted: Iterable[str]) -> int:
        target = frozenset(wanted)
        return sum(1 for deck in self.decks if frozenset(deck) == target)


def harvest(api: Api, clan_names: Sequence[str], players_per_clan: int = 10) -> Harvest:
    """Battle logs of real players, reached through clans because the rankings endpoint is gone."""
    found: list[tuple[str, ...]] = []
    games = 0
    for clan_name in clan_names:
        for clan_tag in clan_tags(api, clan_name, limit=1):
            for player_tag in member_tags(api, clan_tag)[:players_per_clan]:
                log = decks(api, player_tag)
                games += len(log) // 2
                found.extend(log)
    return Harvest(games=games, decks=tuple(found))
