"""Runtime patches that improve Shorts quality without changing app entrypoints.

Python automatically imports `sitecustomize` when it is present on the import path.
This lets us correct a few high-impact behaviors centrally:

- Portuguese fallback scripts are actually written in Portuguese.
- Fallback metadata gets non-empty tags and a valid #Shorts description.
- Script-generation prompts are tightened so the model is pushed toward a mini-story
  with conflict, dialogue, payoff, and scene-to-scene progression instead of generic
  explainer narration.
- Weak, repetitive story beats are scored more harshly before rendering.
"""

from __future__ import annotations

from typing import Any, Dict, List


_GENERIC_STORY_PHRASES = (
    "the first clue is smaller",
    "the final result is simple",
    "that is the reason people keep watching",
    "then the pattern starts to grow",
    "that is where the twist makes everything click together",
)


def _normalize_topic_tokens(topic: str) -> List[str]:
    tokens: List[str] = []
    for raw in str(topic or "").split():
        clean = raw.strip().strip(".,!?;:\"'()[]{}")
        if len(clean) < 3:
            continue
        lower = clean.lower()
        if lower not in tokens:
            tokens.append(lower)
    if "shorts" not in tokens:
        tokens.append("shorts")
    return tokens[:12]


def _script_narration(script_data: Any) -> str:
    if not isinstance(script_data, list):
        return ""
    parts: List[str] = []
    for scene in script_data:
        if not isinstance(scene, dict):
            continue
        value = str(scene.get("voiceover") or scene.get("text") or "").strip()
        if value:
            parts.append(value)
    return " ".join(parts)


def _strengthen_script_prompt(prompt: str) -> str:
    text = str(prompt or "")
    if "Write a video package that can compete with top Shorts" not in text and "Fix the previous draft" not in text:
        return text

    extra_rules = """

Additional hard requirements:
- Open with tension, stakes, curiosity, or a surprising claim within the first scene.
- Build a human mini-story with a clear want, obstacle, turn, and payoff.
- Every scene must add NEW information or a NEW emotion.
- Prefer dialogue and action over explanation. Use narration only to bridge beats.
- Avoid generic lines such as "the first clue is smaller" or "the final result is simple".
- Captions must be short, punchy, and scene-specific.
- visual_1 and visual_2 must feel distinct for every scene.
- Keep the energy arc obvious: hook -> setup -> escalation -> turn -> reveal -> payoff -> ending.
- The final scene must resolve the tension with a memorable line, not a bland summary.
- If the language is Portuguese, write naturally in Brazilian Portuguese.
""".rstrip()

    return text + extra_rules


def _build_pt_br_fallback(topic: str) -> List[Dict[str, Any]]:
    topic_text = str(topic or "o tema").strip() or "o tema"
    topic_lower = topic_text.lower()

    return [
        {
            "text": f"Por que {topic_lower} parece errado logo no primeiro olhar?",
            "voiceover": f"Por que {topic_lower} parece errado logo no primeiro olhar?",
            "dialogue": "Espera... tem algo estranho aqui.",
            "captions": "Gancho direto",
            "visual_1": "surprised face close up",
            "visual_2": "sharp tension close up",
            "mood": "hook",
        },
        {
            "text": "O detalhe que entrega tudo estava escondido no lugar mais óbvio.",
            "voiceover": "O detalhe que entrega tudo estava escondido no lugar mais óbvio.",
            "dialogue": "Olha bem ali.",
            "captions": "Detalhe escondido",
            "visual_1": "small detail macro",
            "visual_2": "person inspecting object",
            "mood": "context",
        },
        {
            "text": "Quando a pista aparece, a conversa muda de tom na hora.",
            "voiceover": "Quando a pista aparece, a conversa muda de tom na hora.",
            "dialogue": "Agora ficou sério.",
            "captions": "A tensão sobe",
            "visual_1": "growing tension graphic",
            "visual_2": "fast motion streaks",
            "mood": "explain",
        },
        {
            "text": "A virada muda completamente o que a gente achava que estava vendo.",
            "voiceover": "A virada muda completamente o que a gente achava que estava vendo.",
            "dialogue": "Isso muda tudo.",
            "captions": "A virada",
            "visual_1": "light bulb moment",
            "visual_2": "story twist reveal",
            "mood": "turn",
        },
        {
            "text": "A revelação final deixa o caminho mais claro e mais intenso ao mesmo tempo.",
            "voiceover": "A revelação final deixa o caminho mais claro e mais intenso ao mesmo tempo.",
            "dialogue": "Agora entendi.",
            "captions": "A revelação",
            "visual_1": "clear summary graphic",
            "visual_2": "satisfied reaction",
            "mood": "reveal",
        },
        {
            "text": "É por isso que o último segundo é o que mais gruda na memória.",
            "voiceover": "É por isso que o último segundo é o que mais gruda na memória.",
            "dialogue": "E esse é o impacto.",
            "captions": "Fecha forte",
            "visual_1": "watching till end",
            "visual_2": "final punch line",
            "mood": "ending",
        },
    ]


def _build_en_fallback_outline(topic: str) -> List[Dict[str, Any]]:
    topic_text = str(topic or "the topic").strip() or "the topic"
    topic_lower = topic_text.lower()

    return [
        {
            "text": f"Why does {topic_lower} look wrong the moment you notice it?",
            "voiceover": f"Why does {topic_lower} look wrong the moment you notice it?",
            "dialogue": "Wait... something is off.",
            "captions": "Direct hook",
            "visual_1": "surprised face close up",
            "visual_2": "sharp tension close up",
            "mood": "hook",
        },
        {
            "text": "The clue was hiding in the most obvious place all along.",
            "voiceover": "The clue was hiding in the most obvious place all along.",
            "dialogue": "Look right there.",
            "captions": "Hidden clue",
            "visual_1": "small detail macro",
            "visual_2": "person inspecting object",
            "mood": "context",
        },
        {
            "text": "Once that clue lands, the whole story changes pace.",
            "voiceover": "Once that clue lands, the whole story changes pace.",
            "dialogue": "Now it is getting serious.",
            "captions": "Pressure builds",
            "visual_1": "growing tension graphic",
            "visual_2": "fast motion streaks",
            "mood": "explain",
        },
        {
            "text": "The turn reframes everything in one clean, sharp beat.",
            "voiceover": "The turn reframes everything in one clean, sharp beat.",
            "dialogue": "That changes everything.",
            "captions": "The turn",
            "visual_1": "light bulb moment",
            "visual_2": "story twist reveal",
            "mood": "turn",
        },
        {
            "text": "The reveal makes the whole setup feel bigger and smarter.",
            "voiceover": "The reveal makes the whole setup feel bigger and smarter.",
            "dialogue": "Now it makes sense.",
            "captions": "The reveal",
            "visual_1": "clear summary graphic",
            "visual_2": "satisfied reaction",
            "mood": "reveal",
        },
        {
            "text": "That final beat is the one people remember after the swipe.",
            "voiceover": "That final beat is the one people remember after the swipe.",
            "dialogue": "That is the point.",
            "captions": "Finish strong",
            "visual_1": "watching till end",
            "visual_2": "final punch line",
            "mood": "ending",
        },
    ]


def _patch_brain_runtime() -> None:
    try:
        import modules.brain as brain_mod
    except Exception:
        return

    content_brain = getattr(brain_mod, "ContentBrain", None)
    if content_brain is None:
        return

    if getattr(brain_mod._generate, "__name__", "") != "_patched_generate":
        original_generate = brain_mod._generate

        def patched_generate(prompt, retries=4):
            return original_generate(_strengthen_script_prompt(prompt), retries=retries)

        patched_generate.__name__ = "_patched_generate"
        brain_mod._generate = patched_generate  # type: ignore[assignment]

    if getattr(content_brain._derive_dialogue, "__name__", "") != "_patched_derive_dialogue":
        def patched_derive_dialogue(text: str, mood: str):
            clean_text = content_brain._compact_text(text)
            clean_mood = content_brain._compact_text(mood).lower()
            if not clean_text:
                return ""
            if clean_mood == "hook":
                return "Wait—are you serious?"
            if clean_mood == "context":
                return "Look closely at this."
            if clean_mood == "explain":
                return "That is the missing piece."
            if clean_mood == "turn":
                return "Hold on, that changes everything."
            if clean_mood == "reveal":
                return "No way, that is the twist."
            if clean_mood == "ending":
                return "That is why it sticks."
            words = clean_text.split()
            if len(words) <= 6:
                return clean_text
            return " ".join(words[:10]).rstrip(".") + "..."

        patched_derive_dialogue.__name__ = "_patched_derive_dialogue"
        content_brain._derive_dialogue = staticmethod(patched_derive_dialogue)  # type: ignore[assignment]

    if getattr(content_brain._fallback_script, "__name__", "") != "_patched_fallback_script":
        original_fallback = content_brain._fallback_script

        def patched_fallback(self, topic: str, lang: str):
            if str(lang).strip() == "pt-BR":
                return self._sanitize(_build_pt_br_fallback(topic))
            return self._sanitize(_build_en_fallback_outline(topic))

        patched_fallback.__name__ = "_patched_fallback_script"
        content_brain._fallback_script = patched_fallback  # type: ignore[assignment]

    if getattr(content_brain.generate_metadata, "__name__", "") != "_patched_generate_metadata":
        original_generate_metadata = content_brain.generate_metadata

        def patched_generate_metadata(self, topic: str, script_data: Any):
            result = original_generate_metadata(self, topic, script_data)
            if not isinstance(result, dict):
                return result

            title = str(result.get("title", "")).strip() or str(topic or "").strip()[:80]
            description = str(result.get("description", "")).strip()
            if "#shorts" not in description.lower():
                description = f"{description}\n\n#Shorts".strip() if description else f"{title}\n\n#Shorts"
            tags = result.get("tags")
            if not isinstance(tags, list) or not tags:
                tags = _normalize_topic_tokens(topic)

            result = {
                "title": title,
                "description": description,
                "tags": [str(tag).strip().lower() for tag in tags if str(tag).strip()],
            }

            try:
                narration = _script_narration(script_data)
                cache_key = brain_mod._metadata_cache_key(topic, narration)
                cache_path = brain_mod._cache_path(brain_mod.METADATA_CACHE_DIR, cache_key)
                quality = self._score_metadata(result)
                brain_mod._save_json_file(
                    cache_path,
                    {
                        "title": result["title"],
                        "description": result["description"],
                        "tags": result["tags"],
                        "quality": quality,
                    },
                )
            except Exception:
                pass

            return result

        patched_generate_metadata.__name__ = "_patched_generate_metadata"
        content_brain.generate_metadata = patched_generate_metadata  # type: ignore[assignment]

    try:
        from modules.content_quality import ContentQualityScorer
    except Exception:
        ContentQualityScorer = None

    if ContentQualityScorer is not None and getattr(ContentQualityScorer.score_script, "__name__", "") != "_patched_score_script":
        original_score_script = ContentQualityScorer.score_script

        def patched_score_script(scenes):
            result = original_score_script(scenes)
            if not isinstance(result, dict) or not isinstance(scenes, list) or not scenes:
                return result

            score = int(result.get("score", 0))
            issues = list(result.get("issues") or [])
            text_blob = " ".join(
                str(scene.get("text") or scene.get("voiceover") or scene.get("dialogue") or "").lower()
                for scene in scenes
                if isinstance(scene, dict)
            )

            if any(phrase in text_blob for phrase in _GENERIC_STORY_PHRASES):
                score -= 8
                issues.append("generic_story_beats")

            dialogue_count = sum(1 for scene in scenes if isinstance(scene, dict) and str(scene.get("dialogue", "")).strip())
            if dialogue_count / max(1, len(scenes)) < 0.5:
                score -= 6
                issues.append("too_little_dialogue")

            if scenes and not str(scenes[0].get("text", "")).strip().endswith("?"):
                score -= 3
                issues.append("weak_hook_question")

            score = max(0, min(100, score))
            result = {
                "score": score,
                "status": "passed" if score >= 70 else "blocked",
                "issues": issues,
            }
            return result

        patched_score_script.__name__ = "_patched_score_script"
        ContentQualityScorer.score_script = staticmethod(patched_score_script)  # type: ignore[assignment]


_patch_brain_runtime()
