"""One run's json lines folded into a markdown summary with the latency it holds."""

from __future__ import annotations

import json
import math
import pathlib


def write_report(run_dir: pathlib.Path) -> str:
    """Summarise every jsonl file in ``run_dir`` into report.md and return its path."""
    events = _events(run_dir)
    durations = [d for d in (_number(event.get("duration_ms")) for event in events) if d is not None]
    totals = _outcomes(events)
    lines = [
        "# Batch report",
        "",
        f"- events: {len(events)}",
        f"- matches completed: {_count(events, 'match')}",
        f"- decisions: {_count(events, 'decision')}",
        "",
        "## placements",
        f"- confirmed: {totals['confirmed']}",
        f"- rejected: {totals['rejected']}",
        f"- unknown: {totals['unknown']}",
        "",
        "## recovery",
        f"- recoveries: {_count(events, 'recovery')}",
        f"- stops: {_unexpected_stops(events)}",
        f"- reason: {_reason(events)}",
        "",
        "## latency (ms)",
        f"- samples: {len(durations)}",
        f"- p50: {_ms(_percentile(durations, 50))}",
        f"- p95: {_ms(_percentile(durations, 95))}",
        "",
    ]
    path = run_dir / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def _events(run_dir: pathlib.Path) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for path in sorted(run_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # a killed run leaves one truncated tail line
            if isinstance(event, dict):
                events.append(event)
    return events


def _unexpected_stops(events: list[dict[str, object]]) -> int:
    """Stop events that were not a finished batch; the runner always writes one at the end."""
    return sum(
        1 for event in events if event.get("event") == "stop" and event.get("reason") != "completed"
    )


def _count(events: list[dict[str, object]], kind: str) -> int:
    return sum(1 for event in events if event.get("event") == kind)


def _outcomes(events: list[dict[str, object]]) -> dict[str, int]:
    totals = {"confirmed": 0, "rejected": 0, "unknown": 0}
    for event in events:
        name = event.get("outcome")
        if event.get("event") == "outcome" and isinstance(name, str) and name in totals:
            totals[name] += 1
    return totals


def _reason(events: list[dict[str, object]]) -> str:
    for event in reversed(events):
        if event.get("event") == "stop":
            reason = event.get("reason")
            return reason if isinstance(reason, str) else "unknown"
    return "none recorded"


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile; no sample means no number."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(p / 100 * len(values)) - 1)]


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"
