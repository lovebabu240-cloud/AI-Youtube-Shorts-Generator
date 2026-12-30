"""Runtime patches that improve fallback Shorts quality without changing app entrypoints.

Python automatically imports `sitecustomize` when it is present on the import path.
This lets us correct a couple of high-impact fallback behaviors centrally:

- Portuguese fallback scripts are actually written in Portuguese.
- Fallback metadata gets non-empty tags and a valid #Shorts description.
"""

from __future__ import annotations

import os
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


def _build_pt_br_fallback(topic: str) -> List[Dict[str, Any]]:
    topic_text = str(topic or "o tema").strip() or "o tema"
    topic_lower = topic_text.lower()

    outline = [
        {
            "text": f"Por que {topic_lower} parece impossível no começo?",
            "voiceover": f"Por que {topic_lower} parece impossível no começo?",
            "dialogue": "Espera... o quê?",
            "captions": "Gancho inesperado",
            "visual_1": "surprised face close up",
            "visual_2": "dramatic reveal close up",
            "mood": "hook",
        },
        {
            "text": "O primeiro detalhe é menor do que quase todo mundo percebe.",
            "voiceover": "O primeiro detalhe é menor do que quase todo mundo percebe.",
            "dialogue": "Esse detalhe muda tudo.",
            "captions": "Pequena pista",
            "visual_1": "small detail macro",
            "visual_2": "person inspecting object",
            "mood": "context",
        },
        {
            "text": "Depois disso, o padrão cresce e a história acelera de verdade.",
            "voiceover": "Depois disso, o padrão cresce e a história acelera de verdade.",
            "dialogue": "Agora ficou sério.",
            "captions": "O padrão cresce",
            "visual_1": "growing pattern graphic",
            "visual_2": "fast motion streaks",
            "mood": "explain",
        },
        {
            "text": "A virada faz tudo encaixar de um jeito quase imediato.",
            "voiceover": "A virada faz tudo encaixar de um jeito quase imediato.",
            "dialogue": "Isso muda tudo.",
            "captions": "A virada",
            "visual_1": "light bulb moment",
            "visual_2": "story twist reveal",
            "mood": "turn",
        },
        {
            "text": "No final, o resultado fica simples, forte e memorável.",
            "voiceover": "No final, o resultado fica simples, forte e memorável.",
            "dialogue": "Agora faz sentido.",
            "captions": "Fechamento forte",
            "visual_1": "clear summary graphic",
            "visual_2": "satisfied reaction",
            "mood": "reveal",
        },
        {
            "text": "É por isso que tanta gente assiste até o fim.",
            "voiceover": "É por isso que tanta gente assiste até o fim.",
            "dialogue": "E esse é o ponto.",
            "captions": "Vale até o fim",
            "visual_1": "watching till end",
            "visual_2": "final punch line",
            "mood": "ending",
        },
    ]
    return outline


def _patch_brain_runtime() -> None:
    try:
        import modules.brain as brain_mod
    except Exception:
        return

    content_brain = getattr(brain_mod, "ContentBrain", None)
    if content_brain is None:
        return

    if getattr(content_brain._fallback_script, "__name__", "") != "_fallback_script":
        original_fallback = content_brain._fallback_script

        def patched_fallback(self, topic: str, lang: str):
            if str(lang).strip() == "pt-BR":
                return self._sanitize(_build_pt_br_fallback(topic))
            return original_fallback(self, topic, lang)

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


_patch_brain_runtime()
