#!/usr/bin/env python3
"""Smart entrypoint for the YouTube Shorts pipeline.

This wrapper keeps the existing pipeline intact, but lets scheduled runs obey an
optional publish window. When the window is closed, the workflow exits cleanly
instead of generating more backlog. Manual recovery modes still bypass the
window so pending uploads can be cleared.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, time
from zoneinfo import ZoneInfo

import daily_pipeline


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def _parse_hhmm(value: str) -> time | None:
    if not value:
        return None
    try:
        hour_text, minute_text = value.split(":", 1)
        hour = int(hour_text)
        minute = int(minute_text)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return time(hour=hour, minute=minute)
    except Exception:
        return None
    return None


def _publish_window_open() -> tuple[bool, str]:
    start = _parse_hhmm(_env("AUTOMATION_PUBLISH_WINDOW_START"))
    end = _parse_hhmm(_env("AUTOMATION_PUBLISH_WINDOW_END"))
    if start is None or end is None:
        return True, "no_window_configured"

    timezone_name = _env("AUTOMATION_TIMEZONE") or daily_pipeline.AutomationState.load().timezone
    try:
        now = datetime.now(ZoneInfo(timezone_name))
    except Exception:
        now = datetime.now()

    current = now.time()
    if start <= end:
        open_now = start <= current < end
    else:
        # Overnight window, e.g. 22:00-02:00.
        open_now = current >= start or current < end

    reason = f"window_{'open' if open_now else 'closed'}_{start.strftime('%H:%M')}-{end.strftime('%H:%M')}"
    return open_now, reason


def main() -> int:
    parser = argparse.ArgumentParser(description="Smart wrapper around daily_pipeline.py")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--lang", choices=["pt-BR", "en"], default="pt-BR")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.status or args.self_check or args.upload_only:
        # Manual recovery and diagnostics should not be blocked by a publish window.
        return daily_pipeline.main()

    force_run = _env("AUTOMATION_FORCE_RUN").lower() in {"1", "true", "yes", "on"}
    open_now, reason = _publish_window_open()
    if not open_now and not force_run:
        state = daily_pipeline.AutomationState.load()
        pending = daily_pipeline._pending_video_count()
        daily_pipeline._write_health_report(
            "waiting_for_publish_window",
            state,
            check_type="pipeline",
            reason=reason,
            pending_before=pending,
            publish_window_start=_env("AUTOMATION_PUBLISH_WINDOW_START") or None,
            publish_window_end=_env("AUTOMATION_PUBLISH_WINDOW_END") or None,
        )
        daily_pipeline.log(
            f"⏸️ Publish window closed ({reason}); skipping generation and upload for this run."
        )
        return 0

    return daily_pipeline.main()


if __name__ == "__main__":
    sys.exit(main())
