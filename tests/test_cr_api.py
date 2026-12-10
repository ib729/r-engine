"""The API client is tested against a fake transport, so these tests never touch the network."""

from __future__ import annotations

import cr_api
from cards import CardData

HOG_26 = ("Cannon", "Fireball", "Hog Rider", "Ice Golem", "Ice Spirit", "Musketeer", "Skeletons", "The Log")


def battle(*decks: tuple[str, ...]) -> dict[str, object]:
    sides = [{"cards": [{"name": name} for name in deck]} for deck in decks]
    return {"team": sides[:1], "opponent": sides[1:2]}


def api(routes: dict[str, object]) -> tuple[cr_api.Api, list[str]]:
    seen: list[str] = []

    def get(path: str) -> object:
        seen.append(path)
        for prefix in sorted(routes, key=len, reverse=True):
            if path.startswith(prefix):
                return routes[prefix]
        raise KeyError(path)

    return cr_api.Api(get), seen


def test_card_costs_skip_a_card_that_has_no_cost() -> None:
    client, _ = api({"/cards": {"items": [{"name": "Knight", "elixirCost": 3}, {"name": "Mirror", "id": 1}]}})
    assert cr_api.card_costs(client) == {"Knight": 3}


def test_a_cost_mismatch_is_reported_in_plain_words() -> None:
    table = {
        "knight": CardData(key="knight", name="Knight", elixir=4, type="Troop", speed=1.0),
        "hog-rider": CardData(key="hog-rider", name="Hog Rider", elixir=4, type="Troop", speed=2.0),
    }
    assert cr_api.cost_mismatches({"Knight": 3, "Hog Rider": 4}, table) == ("Knight: vendored 4, official 3",)


def test_decks_reads_both_sides_sorted() -> None:
    log = [battle(("Hog Rider", "Cannon") + HOG_26[:6], HOG_26), {"team": [{"cards": []}], "opponent": []}]
    client, _ = api({"/players/": log})
    found = cr_api.decks(client, "#ABC")
    assert len(found) == 2, "one short deck is dropped, the two full ones survive"
    assert found[1] == HOG_26


def test_tags_are_url_encoded_on_the_way_out() -> None:
    client, seen = api({"/clans/": {"items": [{"tag": "#ABC"}]}})
    assert cr_api.member_tags(client, "#ABC") == ("#ABC",)
    assert seen == ["/clans/%23ABC/members?limit=50"]


def test_harvest_counts_games_decks_and_the_hog_26_deck() -> None:
    members = {"items": [{"tag": "#A"}, {"tag": "#B"}]}
    log = [battle(HOG_26, ("Giant", "Musketeer", "Fireball", "Zap", "Bomber", "Skeletons", "Cannon", "Ice Spirit"))]
    client, _ = api({"/clans?": {"items": [{"tag": "#C"}]}, "/clans/": members, "/players/": log})
    harvest = cr_api.harvest(client, ["reddit"], players_per_clan=2)

    assert harvest.games == 2
    assert len(harvest.decks) == 4
    assert harvest.decks_equal_to(HOG_26) == 2
    assert harvest.card_counts()["Hog Rider"] == 2
    assert harvest.deck_counts()[0][1] == 2


def test_harvest_survives_a_player_without_a_log() -> None:
    client, _ = api({"/clans?": {"items": [{"tag": "#C"}]}, "/clans/": {"items": [{"tag": "#A"}]}, "/players/": []})
    assert cr_api.harvest(client, ["reddit"], players_per_clan=1) == cr_api.Harvest(games=0, decks=())
