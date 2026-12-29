"""Lightweight content quality signals for unattended Shorts generation."""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class ContentScore:
    hook: float
    clarity: float
    retention_risk: float
    visual_variety: float

    @property
    def total(self) -> float:
        return round((self.hook + self.clarity + self.visual_variety + (1 - self.retention_risk)) / 4, 3)


def score_script(scenes: List[Dict]) -> ContentScore:
    """Score generated scenes before rendering.

    This is intentionally deterministic so automation can use it without an API call.
    """
    if not scenes:
        return ContentScore(0, 0, 1, 0)

    first = str(scenes[0].get("text", "")).lower()
    hook_words = ("why", "how", "secret", "never", "impossible", "discovered", "did you know")
    hook = min(1.0, sum(word in first for word in hook_words) / 2)

    clear = sum(bool(str(scene.get("text", "")).strip()) for scene in scenes) / len(scenes)
    visuals = sum(bool(scene.get("visual_1") and scene.get("visual_2")) for scene in scenes) / len(scenes)
    repetition = len({str(scene.get("text", "")) for scene in scenes}) / len(scenes)

    return ContentScore(hook, clear, 1 - repetition, visuals)
