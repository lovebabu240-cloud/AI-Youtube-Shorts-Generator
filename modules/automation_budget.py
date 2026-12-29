"""Persistent automation state and quota-cycle helper.

This module keeps the daily/monthly automation counters in a small JSON file so
scheduled runs can decide whether to generate new shorts, upload pending ones,
or pause until the next quota cycle.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict
from zoneinfo import ZoneInfo

PROJECT_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = PROJECT_DIR / "automation_state.json"
DEFAULT_TIMEZONE = os.getenv("AUTOMATION_TIMEZONE", "Asia/Kolkata")
DEFAULT_CYCLE_MODE = os.getenv("AUTOMATION_CYCLE_MODE", "daily").strip().lower() or "daily"
DEFAULT_TARGET_VIDEOS = int(os.getenv("AUTOMATION_TARGET_VIDEOS", "1"))
DEFAULT_MAX_VIDEOS = int(os.getenv("AUTOMATION_MAX_VIDEOS", "3"))
DEFAULT_MAX_GENERATION_ATTEMPTS = int(os.getenv("AUTOMATION_MAX_GENERATION_ATTEMPTS", str(DEFAULT_MAX_VIDEOS)))


def _now() -> datetime:
    return datetime.now(ZoneInfo(DEFAULT_TIMEZONE))


def _cycle_key(now: datetime | None = None) -> str:
    dt = now or _now()
    mode = DEFAULT_CYCLE_MODE
    if mode == "monthly":
        return dt.strftime("%Y-%m")
    if mode == "weekly":
        year, week, _ = dt.isocalendar()
        return f"{year}-W{week:02d}"
    return dt.strftime("%Y-%m-%d")


def _coerce_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


def _coerce_counter(raw: Dict[str, Any], field: str) -> int:
    value = raw.get(field, 0)
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid automation counter: {field}") from exc
    if parsed < 0:
        raise ValueError(f"Automation counter cannot be negative: {field}")
    return parsed


def _validate_cycle_key(cycle_key: str) -> None:
    if not cycle_key:
        return
    try:
        if DEFAULT_CYCLE_MODE == "monthly":
            datetime.strptime(cycle_key, "%Y-%m")
        elif DEFAULT_CYCLE_MODE == "weekly":
            year_text, week_text = cycle_key.split("-W", 1)
            datetime.fromisocalendar(int(year_text), int(week_text), 1)
        else:
            datetime.strptime(cycle_key, "%Y-%m-%d")
    except Exception as exc:
        raise ValueError(f"Invalid automation cycle key: {cycle_key}") from exc


@dataclass
class AutomationState:
    timezone: str = DEFAULT_TIMEZONE
    cycle_mode: str = DEFAULT_CYCLE_MODE
    cycle_key: str = ""
    target_videos: int = DEFAULT_TARGET_VIDEOS
    max_videos: int = DEFAULT_MAX_VIDEOS
    max_generation_attempts: int = DEFAULT_MAX_GENERATION_ATTEMPTS
    generated_attempts_today: int = 0
    published_today: int = 0
    last_run_at: str = ""
    last_generation_at: str = ""
    last_publish_at: str = ""
    notes: str = ""

    @classmethod
    def load(cls) -> "AutomationState":
        if STATE_FILE.exists():
            try:
                raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("state root must be a JSON object")

                if not isinstance(raw, dict):
                    raise ValueError("state root must be a JSON object")

                cycle_key = str(raw.get("cycle_key") or "")
                generated_counter = _coerce_counter(raw, "generated_attempts_today")
                published_counter = _coerce_counter(raw, "published_today")
                _validate_cycle_key(cycle_key)
                if cycle_key and (
                    "generated_attempts_today" not in raw or "published_today" not in raw
                ):
                    raise ValueError("existing cycle is missing required quota counters")
                if not cycle_key and (generated_counter or published_counter):
                    raise ValueError("quota counters cannot be trusted without a cycle key")

                state = cls(
                    timezone=str(raw.get("timezone") or DEFAULT_TIMEZONE),
                    cycle_mode=str(raw.get("cycle_mode") or DEFAULT_CYCLE_MODE),
                    cycle_key=cycle_key,
                    target_videos=_coerce_int(raw.get("target_videos"), DEFAULT_TARGET_VIDEOS),
                    max_videos=_coerce_int(raw.get("max_videos"), DEFAULT_MAX_VIDEOS),
                    max_generation_attempts=_coerce_int(
                        raw.get("max_generation_attempts"), DEFAULT_MAX_GENERATION_ATTEMPTS
                    ),
                    generated_attempts_today=generated_counter,
                    published_today=published_counter,
                    last_run_at=str(raw.get("last_run_at") or ""),
                    last_generation_at=str(raw.get("last_generation_at") or ""),
                    last_publish_at=str(raw.get("last_publish_at") or ""),
                    notes=str(raw.get("notes") or ""),
                )
            except Exception as exc:
                # Never reset quota counters silently: that could exceed daily
                # generation or publishing limits after a damaged state file.
                raise RuntimeError(
                    f"Automation state is unreadable ({STATE_FILE}); refusing to reset counters."
                ) from exc
        else:
            state = cls()

        state._normalize_cycle()
        return state

    def _normalize_cycle(self) -> None:
        current = _cycle_key()
        if self.cycle_key != current:
            self.cycle_key = current
            self.generated_attempts_today = 0
            self.published_today = 0
            self.last_generation_at = ""
            self.last_publish_at = ""
            self.notes = "Cycle reset"

        # Keep the in-memory configuration aligned with the latest env values.
        self.timezone = DEFAULT_TIMEZONE
        self.cycle_mode = DEFAULT_CYCLE_MODE
        self.target_videos = DEFAULT_TARGET_VIDEOS
        self.max_videos = DEFAULT_MAX_VIDEOS
        self.max_generation_attempts = DEFAULT_MAX_GENERATION_ATTEMPTS

    def save(self) -> None:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        temp_path = STATE_FILE.with_name(STATE_FILE.name + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, STATE_FILE)

    @property
    def remaining_generation_attempts(self) -> int:
        return max(0, self.max_generation_attempts - self.generated_attempts_today)

    @property
    def remaining_publish_slots(self) -> int:
        return max(0, self.max_videos - self.published_today)

    @property
    def minimum_remaining_to_hit_target(self) -> int:
        return max(0, self.target_videos - self.published_today)

    def record_generation_attempt(self, count: int) -> None:
        if count <= 0:
            return
        self.generated_attempts_today += count
        self.last_generation_at = _now().isoformat(timespec="seconds")
        self.last_run_at = self.last_generation_at

    def record_publications(self, count: int) -> None:
        if count <= 0:
            return
        self.published_today += count
        self.last_publish_at = _now().isoformat(timespec="seconds")
        self.last_run_at = self.last_publish_at

    def summarize(self) -> str:
        return (
            f"cycle={self.cycle_key} | "
            f"published={self.published_today}/{self.max_videos} | "
            f"generated={self.generated_attempts_today}/{self.max_generation_attempts} | "
            f"target={self.target_videos}"
        )

    def plan_generation_count(self, requested: int) -> int:
        requested = max(0, requested)
        return min(requested, self.remaining_generation_attempts, self.remaining_publish_slots)

    def plan_publish_count(self, requested: int | None = None) -> int:
        if requested is None:
            requested = self.remaining_publish_slots
        return min(max(0, requested), self.remaining_publish_slots)
