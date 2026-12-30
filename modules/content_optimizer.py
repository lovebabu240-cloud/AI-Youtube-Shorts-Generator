"""Lightweight content quality signals for unattended Shorts generation."""

from dataclasses import dataclass
import re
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


_HOOK_TRIGGERS = (
    "why",
    "how",
    "secret",
    "never",
    "impossible",
    "discovered",
    "surprising",
    "strange",
    "hidden",
    "nobody",
    "experts",
    "what",
    "could",
    "did you know",
)

_PAYOFF_TRIGGERS = (
    "that is why",
    "which is why",
    "in the end",
    "as a result",
    "finally",
    "so",
    "therefore",
    "this means",
)

_GENERIC_VISUAL_TOKENS = (
    "b-roll",
    "broll",
    "background",
    "clip",
    "footage",
    "scene",
    "shot",
    "video",
)

_GENERIC_STORY_BEATS = (
    "the first clue is smaller",
    "the final result is simple",
    "that is the reason people keep watching",
    "then the pattern starts to grow",
    "that is where the twist makes everything click together",
    "it all lands exactly how you expect now",
    "suddenly the outcome feels much bigger than the setup suggested",
)


def _normalize_text(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def _contains_any(text: str, phrases) -> bool:
    return any(phrase in text for phrase in phrases)


def _hook_strength(first_text: str) -> float:
    if not first_text:
        return 0.0

    score = 0.0
    if _contains_any(first_text, _HOOK_TRIGGERS):
        score += 0.55
    if "?" in first_text:
        score += 0.15
    if any(char.isdigit() for char in first_text):
        score += 0.10
    if len(first_text) >= 50:
        score += 0.10
    if len(first_text) >= 80:
        score += 0.05
    if first_text.startswith(("in ", "on ", "at ")) and len(first_text) >= 60:
        score += 0.05
    return min(1.0, score)


def _visual_is_generic(visual: str) -> bool:
    normalized = _normalize_text(visual)
    return not normalized or _contains_any(normalized, _GENERIC_VISUAL_TOKENS)


def _story_is_generic(text: str) -> bool:
    normalized = _normalize_text(text)
    return bool(normalized) and _contains_any(normalized, _GENERIC_STORY_BEATS)


def score_script(scenes: List[Dict]) -> ContentScore:
    """Score generated scenes before rendering.

    This is intentionally deterministic so automation can use it without an API call.
    """
    if not scenes:
        return ContentScore(0, 0, 1, 0)

    normalized_texts: List[str] = []
    visual_pairs: List[str] = []
    complete_scenes = 0
    weak_scene_count = 0
    dialogue_count = 0
    sound_count = 0
    caption_count = 0
    edit_count = 0
    camera_count = 0
    rich_scene_count = 0
    generic_story_count = 0

    for scene in scenes:
        text = _normalize_text(scene.get("text", ""))
        voiceover = _normalize_text(scene.get("voiceover", ""))
        visual_1 = _normalize_text(scene.get("visual_1", ""))
        visual_2 = _normalize_text(scene.get("visual_2", ""))
        dialogue = _normalize_text(scene.get("dialogue", ""))
        sound = _normalize_text(scene.get("sound", ""))
        captions = _normalize_text(scene.get("captions", ""))
        edit = _normalize_text(scene.get("edit", ""))
        camera = _normalize_text(scene.get("camera", ""))

        spoken = text or voiceover
        if _story_is_generic(f"{spoken} {voiceover}"):
            generic_story_count += 1
        normalized_texts.append(spoken)
        visual_pairs.append(f"{visual_1}|{visual_2}")

        if spoken and len(spoken) >= 20 and visual_1 and visual_2 and visual_1 != visual_2:
            complete_scenes += 1
        if not spoken or len(spoken) < 20 or not visual_1 or not visual_2:
            weak_scene_count += 1

        if dialogue:
            dialogue_count += 1
        if sound:
            sound_count += 1
        if captions:
            caption_count += 1
        if edit:
            edit_count += 1
        if camera:
            camera_count += 1
        if dialogue and sound and captions and edit and camera:
            rich_scene_count += 1

    first = normalized_texts[0]
    hook = _hook_strength(first)

    clarity = round(min(1.0, complete_scenes / len(scenes)), 3)

    unique_text_ratio = len(set(normalized_texts)) / len(normalized_texts)
    unique_visual_ratio = len(set(visual_pairs)) / len(visual_pairs)

    payoff = 0.45
    last_text = normalized_texts[-1] if normalized_texts else ""
    if last_text and _contains_any(last_text, _PAYOFF_TRIGGERS):
        payoff = 1.0
    elif last_text and len(last_text) >= 40:
        payoff = 0.75
    elif last_text:
        payoff = 0.55

    structure_health = (unique_text_ratio * 0.45) + (unique_visual_ratio * 0.3) + (payoff * 0.15)
    scene_total = max(1, len(scenes))
    if dialogue_count / scene_total >= 0.6:
        structure_health += 0.04
    if sound_count / scene_total >= 0.6:
        structure_health += 0.02
    if caption_count / scene_total >= 0.6:
        structure_health += 0.02
    if edit_count / scene_total >= 0.6:
        structure_health += 0.02
    if camera_count / scene_total >= 0.6:
        structure_health += 0.01
    if rich_scene_count / scene_total >= 0.5:
        structure_health += 0.03
    if generic_story_count:
        structure_health -= min(0.25, 0.08 * generic_story_count)

    retention_risk = round(max(0.0, min(1.0, 1.0 - min(1.0, structure_health))), 3)

    visual_variety = round(min(1.0, unique_visual_ratio), 3)

    if any(_visual_is_generic(scene.get("visual_1", "")) or _visual_is_generic(scene.get("visual_2", "")) for scene in scenes):
        visual_variety = round(max(0.0, visual_variety - 0.05), 3)

    if weak_scene_count:
        retention_risk = round(min(1.0, retention_risk + min(0.2, weak_scene_count / (len(scenes) * 5))), 3)
    if generic_story_count:
        retention_risk = round(min(1.0, retention_risk + min(0.25, 0.06 * generic_story_count)), 3)
        hook = round(max(0.0, hook - min(0.25, 0.04 * generic_story_count)), 3)

    return ContentScore(hook, clarity, retention_risk, visual_variety)
