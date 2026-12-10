from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import calibration
import cards as carddb
import hud
import main
import match_screen
from actions import CardSpec, Deck
from frame import Frame

TABLE = carddb.load_cards()
OFFSCREEN = hud.Region(x=5000, y=5000, width=8, height=8)
BLUE = (120.0, 255.0, 255.0)


def make_frame() -> Frame:
    image = np.zeros((900, 1600, 3), dtype=np.uint8)
    image[90:270, 160:480] = (255, 0, 0)
    return Frame(seq=7, timestamp=12.5, image=image)


def make_config() -> main.Config:
    playing = match_screen.Region(x=0.1, y=0.1, w=0.2, h=0.2, hsv=BLUE)
    return main.Config(
        profile=calibration.ArenaProfile(
            frame_width=1600,
            frame_height=900,
            own_left_x=400.0,
            own_left_y=850.0,
            own_right_x=1200.0,
            own_right_y=850.0,
            enemy_right_x=1200.0,
            enemy_right_y=50.0,
            enemy_left_x=400.0,
            enemy_left_y=50.0,
        ),
        signatures=match_screen.ScreenSignatures(ready=(), entering=(), playing=(playing,), results=()),
        deck=Deck(cards=(CardSpec(name="knight", cost=3),)),
        regions=hud.HudRegions(
            elixir_bar=OFFSCREEN,
            hand=(OFFSCREEN, OFFSCREEN, OFFSCREEN, OFFSCREEN),
            own_king=OFFSCREEN,
            own_left=OFFSCREEN,
            own_right=OFFSCREEN,
            enemy_king=OFFSCREEN,
            enemy_left=OFFSCREEN,
            enemy_right=OFFSCREEN,
        ),
        templates={},
        digits=hud.DigitTemplates(digits={}),
        cards=TABLE,
        model=None,
    )


def test_perception_folds_one_frame_into_a_state() -> None:
    perception = main.Perception(make_config())
    state = perception(make_frame())
    assert state.screen == "playing"
    assert (state.frame_seq, state.timestamp) == (7, 12.5)
    assert state.elixir is None
    assert state.units == ()
    assert [slot.card for slot in state.hand] == [None, None, None, None]
    assert perception.last is state


def test_detector_is_optional() -> None:
    assert make_config().model is None


@pytest.mark.parametrize("payload", ['{"name": "knight"}', '["not-a-card"]', '[{"name": 3, "cost": 3}]'])
def test_load_deck_rejects_junk(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "deck.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(SystemExit):
        _ = main.load_deck(path, TABLE)


def test_load_deck_and_hud_read_what_the_config_writes(tmp_path: Path) -> None:
    deck_path = tmp_path / "deck.json"
    _ = deck_path.write_text('[{"name": "knight", "cost": 3, "max_row": 27}]', encoding="utf-8")
    assert main.load_deck(deck_path, TABLE).by_name()["knight"].max_row == 27
    hud_path = tmp_path / "hud.json"
    regions = {name: [1, 2, 3, 4] for name in ("elixir_bar", "own_king", "own_left", "own_right", "enemy_king", "enemy_left", "enemy_right")}
    _ = hud_path.write_text(json.dumps({**regions, "hand": [[1, 2, 3, 4]] * 4}), encoding="utf-8")
    assert main.load_hud(hud_path).hand[3] == hud.Region(x=1, y=2, width=3, height=4)


def test_report_command_summarises_a_run(tmp_path: Path) -> None:
    _ = (tmp_path / "events.jsonl").write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                {"event": "match", "index": 1},
                {"event": "decision", "duration_ms": 4.0},
                {"event": "decision", "duration_ms": 9.0},
            )
        ),
        encoding="utf-8",
    )
    assert main.main(["report", "--run", str(tmp_path)]) == 0
    assert "Batch report" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_load_deck_reads_keys_from_the_card_data(tmp_path: Path) -> None:
    path = tmp_path / "deck.json"
    _ = path.write_text('["knight", "arrows"]', encoding="utf-8")
    deck = main.load_deck(path, TABLE).by_name()
    assert (deck["knight"].cost, deck["knight"].max_row) == (3, 15)
    assert (deck["arrows"].cost, deck["arrows"].max_row) == (3, 31)
