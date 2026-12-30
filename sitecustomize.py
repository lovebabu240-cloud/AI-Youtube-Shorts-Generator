"""Runtime patches that improve Shorts quality without changing app entrypoints.

Python automatically imports `sitecustomize` when it is present on the import path.
This lets us correct a few high-impact behaviors centrally:

- Fallback metadata gets non-empty tags and a valid #Shorts description.
- Script-generation prompts are tightened so the model is pushed toward a mini-story
  with conflict, dialogue, payoff, and scene-to-scene progression instead of generic
  explainer narration.
- The legacy pt-BR fallback is upgraded to natural Brazilian Portuguese so live
  output stays consistent even when the source fallback is still stale.
"""

from __future__ import annotations

from typing import Any, Dict, List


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
- If the language is Portuguese, write naturally in Brazilian Portuguese and do not leave English
  fallback phrases in the story beats, captions, or dialogue.
""".rstrip()

    return text + extra_rules


def _build_pt_br_fallback(topic: str) -> List[Dict[str, Any]]:
    topic_text = str(topic or "o tema").strip() or "o tema"
    topic_lower = topic_text.lower()

    return [
        {
            "text": f"Por que {topic_lower} parece simples... até você olhar de perto?",
            "voiceover": f"Por que {topic_lower} parece simples... até você olhar de perto?",
            "dialogue": "Espera aí, tem algo estranho nisso.",
            "captions": "Gancho forte",
            "visual_1": "surprised face close up",
            "visual_2": "sharp tension close up",
            "mood": "hook",
        },
        {
            "text": "A primeira pista passa despercebida porque está no lugar mais óbvio.",
            "voiceover": "A primeira pista passa despercebida porque está no lugar mais óbvio.",
            "dialogue": "Olha bem esse detalhe.",
            "captions": "Pista escondida",
            "visual_1": "small detail macro",
            "visual_2": "person inspecting object",
            "mood": "context",
        },
        {
            "text": "Quando a ideia encaixa, a história ganha ritmo na hora.",
            "voiceover": "Quando a ideia encaixa, a história ganha ritmo na hora.",
            "dialogue": "Agora ficou sério.",
            "captions": "O ritmo sobe",
            "visual_1": "growing tension graphic",
            "visual_2": "fast motion streaks",
            "mood": "explain",
        },
        {
            "text": "A virada muda tudo o que parecia óbvio segundos antes.",
            "voiceover": "A virada muda tudo o que parecia óbvio segundos antes.",
            "dialogue": "Isso muda tudo.",
            "captions": "A virada",
            "visual_1": "light bulb moment",
            "visual_2": "story twist reveal",
            "mood": "turn",
        },
        {
            "text": "A revelação final deixa a resposta clara e difícil de esquecer.",
            "voiceover": "A revelação final deixa a resposta clara e difícil de esquecer.",
            "dialogue": "Agora entendi de verdade.",
            "captions": "A revelação",
            "visual_1": "clear summary graphic",
            "visual_2": "satisfied reaction",
            "mood": "reveal",
        },
        {
            "text": "É esse fechamento que faz a ideia grudar na cabeça.",
            "voiceover": "É esse fechamento que faz a ideia grudar na cabeça.",
            "dialogue": "E é por isso que funciona.",
            "captions": "Fecha forte",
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

    if getattr(content_brain._fallback_script, "__name__", "") != "_patched_fallback_script":
        original_fallback = content_brain._fallback_script

        def patched_fallback(self, topic: str, lang: str):
            if str(lang).strip() == "pt-BR":
                return self._sanitize(_build_pt_br_fallback(topic))
            return original_fallback(self, topic, lang)

        patched_fallback.__name__ = "_patched_fallback_script"
        content_brain._fallback_script = patched_fallback  # type: ignore[assignment]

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


_patch_brain_runtime()
