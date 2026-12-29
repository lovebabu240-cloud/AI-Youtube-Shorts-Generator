from typing import Any, Dict, List


class ContentQualityScorer:
    """Pre-render quality gate for AI generated Shorts."""

    MIN_SCENES = 6

    @staticmethod
    def score_script(scenes: Any) -> Dict[str, Any]:
        if not isinstance(scenes, list) or not scenes:
            return {"score": 0, "status": "blocked", "issues": ["missing_scenes"]}

        score = 100
        issues: List[str] = []

        if len(scenes) < ContentQualityScorer.MIN_SCENES:
            score -= 20
            issues.append("too_few_scenes")

        for index, scene in enumerate(scenes):
            if not isinstance(scene, dict):
                score -= 10
                issues.append(f"invalid_scene_{index}")
                continue

            text = str(scene.get("text", "")).strip()
            if len(text) < 20:
                score -= 5
                issues.append(f"weak_scene_{index}")

            if not scene.get("visual_1") or not scene.get("visual_2"):
                score -= 5
                issues.append(f"missing_visuals_{index}")

        first_text = str(scenes[0].get("text", "")).lower()
        hook_words = ["why", "how", "secret", "never", "impossible", "discovered"]
        if not any(word in first_text for word in hook_words):
            score -= 10
            issues.append("weak_hook")

        score = max(0, score)
        return {
            "score": score,
            "status": "passed" if score >= 70 else "blocked",
            "issues": issues,
        }
