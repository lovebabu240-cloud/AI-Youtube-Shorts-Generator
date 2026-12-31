#!/usr/bin/env python3
"""Direct entrypoint for the YouTube Shorts pipeline.

Scheduled workflow runs should execute the pipeline immediately instead of
waiting for an optional publish window. Manual recovery modes still use the
same pipeline entrypoint, so the workflow remains consistent across scheduled
and manual runs.
"""

from __future__ import annotations

import argparse
import sys

import daily_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Entry point around daily_pipeline.py")
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--lang", choices=["pt-BR", "en"], default="pt-BR")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--upload-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    parser.parse_args()

    return daily_pipeline.main()


if __name__ == "__main__":
    sys.exit(main())
