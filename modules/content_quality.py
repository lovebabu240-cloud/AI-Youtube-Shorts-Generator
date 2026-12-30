from typing import Any, Dict, List
import re


class ContentQualityScorer:
    """Pre-render quality gate for AI generated Shorts."""

    MIN_SCENES = 6
    MIN_TEXT_LENGTH = 20
    MIN_CAPTION_LENGTH = 2
    MAX_CAPTION_LENGTH = 72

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
    _MOOD_SET = {"hook", "context", "explain", "turn", "reveal", "ending"}

    @staticmethod
    def _normalize_text(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip().lower()

    @classmethod
    def _contains_any(cls, text: str, phrases) -> bool:
        return any(phrase in text for phrase in phrases)

    @classmethod
    def _hook_strength(cls, first_text: str) -> float:
        if not first_text:
            return 0.0

        score = 0.0
        if cls._contains_any(first_text, cls._HOOK_TRIGGERS):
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

    @classmethod
    def _visual_is_generic(cls, visual: str) -> bool:
        normalized = cls._normalize_text(visual)
        return not normalized or cls._contains_any(normalized, cls._GENERIC_VISUAL_TOKENS)

    @classmethod
    def _story_is_generic(cls, text: str) -> bool:
        normalized = cls._normalize_text(text)
        return bool(normalized) and cls._contains_any(normalized, cls._GENERIC_STORY_BEATS)

    @staticmethod
    def _has_rich_fields(scene: Dict[str, Any]) -> bool:
        return all(
            bool(str(scene.get(field, "")).strip())
            for field in ("voiceover", "dialogue", "captions", "sound", "edit", "camera")
        )

    @staticmethod
    def score_script(scenes: Any) -> Dict[str, Any]:
        if not isinstance(scenes, list) or not scenes:
            return {"score": 0, "status": "blocked", "issues": ["missing_scenes"]}

        score = 100
        issues: List[str] = []
        normalized_texts: List[str] = []
        normalized_visual_pairs: List[str] = []
        strong_scene_count = 0
        rich_scene_count = 0
        dialogue_count = 0
        sound_count = 0
        caption_count = 0
        edit_count = 0
        camera_count = 0
        mood_count = 0
        generic_story_count = 0

        if len(scenes) < ContentQualityScorer.MIN_SCENES:
            score -= 20
            issues.append("too_few_scenes")

        for index, scene in enumerate(scenes):
            if not isinstance(scene, dict):
                score -= 10
                issues.append(f"invalid_scene_{index}")
                continue

            text = ContentQualityScorer._normalize_text(scene.get("text", ""))
            voiceover = ContentQualityScorer._normalize_text(scene.get("voiceover", ""))
            dialogue = ContentQualityScorer._normalize_text(scene.get("dialogue", ""))
            visual_1 = ContentQualityScorer._normalize_text(scene.get("visual_1", ""))
            visual_2 = ContentQualityScorer._normalize_text(scene.get("visual_2", ""))
            sound = ContentQualityScorer._normalize_text(scene.get("sound", ""))
            captions = ContentQualityScorer._normalize_text(scene.get("captions", ""))
            edit = ContentQualityScorer._normalize_text(scene.get("edit", ""))
            camera = ContentQualityScorer._normalize_text(scene.get("camera", ""))
            mood = ContentQualityScorer._normalize_text(scene.get("mood", ""))

            combined_story_text = f"{text} {voiceover}".strip()
            if ContentQualityScorer._story_is_generic(combined_story_text):
                generic_story_count += 1

            normalized_texts.append(text or voiceover)
            normalized_visual_pairs.append(f"{visual_1}|{visual_2}")

            if len(text or voiceover) < ContentQualityScorer.MIN_TEXT_LENGTH:
                score -= 8
                issues.append(f"weak_scene_{index}")
            else:
                strong_scene_count += 1

            if not visual_1 or not visual_2:
                score -= 8
                issues.append(f"missing_visuals_{index}")
            elif visual_1 == visual_2:
                score -= 4
                issues.append(f"repeated_visual_pair_{index}")

            if ContentQualityScorer._visual_is_generic(visual_1) or ContentQualityScorer._visual_is_generic(visual_2):
                score -= 3
                issues.append(f"generic_visuals_{index}")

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
            if mood in ContentQualityScorer._MOOD_SET:
                mood_count += 1

            if ContentQualityScorer._has_rich_fields(scene):
                rich_scene_count += 1

            if captions and not (ContentQualityScorer.MIN_CAPTION_LENGTH <= len(captions) <= ContentQualityScorer.MAX_CAPTION_LENGTH):
                score -= 2
                issues.append(f"caption_length_{index}")

        unique_text_ratio = len(set(normalized_texts)) / len(normalized_texts)
        unique_visual_ratio = len(set(normalized_visual_pairs)) / len(normalized_visual_pairs)

        if unique_text_ratio < 0.9:
            score -= 10
            issues.append("repeated_scene_text")
        elif unique_text_ratio < 1.0:
            score -= 4
            issues.append("some_repeated_scene_text")

        if unique_visual_ratio < 0.9:
            score -= 8
            issues.append("repeated_visuals")
        elif unique_visual_ratio < 1.0:
            score -= 3
            issues.append("some_repeated_visuals")

        first_text = normalized_texts[0] if normalized_texts else ""
        hook_strength = ContentQualityScorer._hook_strength(first_text)
        if hook_strength < 0.45:
            score -= 15
            issues.append("weak_hook")
        elif hook_strength < 0.65:
            score -= 5
            issues.append("soft_hook")

        last_text = normalized_texts[-1] if normalized_texts else ""
        if last_text and not ContentQualityScorer._contains_any(last_text, ContentQualityScorer._PAYOFF_TRIGGERS):
            score -= 5
            issues.append("weak_payoff")

        if generic_story_count:
            score -= min(18, 8 + generic_story_count * 2)
            issues.append("generic_story_beats")

        if strong_scene_count < max(4, len(scenes) - 1):
            score -= 5
            issues.append("too_many_short_scenes")

        scene_total = max(1, len(scenes))
        if len(scenes) >= 6 and unique_text_ratio >= 0.95 and unique_visual_ratio >= 0.95 and hook_strength >= 0.65:
            score += 2
        if dialogue_count / scene_total >= 0.6:
            score += 2
        if sound_count / scene_total >= 0.6:
            score += 1
        if caption_count / scene_total >= 0.6:
            score += 1
        if edit_count / scene_total >= 0.6:
            score += 1
        if camera_count / scene_total >= 0.6:
            score += 1
        if mood_count / scene_total >= 0.8:
            score += 1
        if rich_scene_count / scene_total >= 0.5:
            score += 2

        score = max(0, min(100, score))
        return {
            "score": score,
            "status": "passed" if score >= 70 else "blocked",
            "issues": issues,
        }
