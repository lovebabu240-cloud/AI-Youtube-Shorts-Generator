import hashlib
import json
import os
import random
import re
import time
from typing import Any, Dict, Iterable, List, Optional

from dotenv import load_dotenv
from google import genai

from modules.content_optimizer import score_script as score_content_script
from modules.content_quality import ContentQualityScorer
from modules.learning_memory import rank_topics, record_topic_event

load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"
LEGACY_MODEL_ALIASES = {"gemini-3.5-flash": "gemini-3.8-flash"}
RETRYABLE_STATUSES = (429, 500, 502, 503, 504)
MAX_RETRY_WAIT = 90
TOPIC_MEMORY_FILE = os.path.join(os.getcwd(), "assets", "final", "topic_memory.json")
SCRIPT_CACHE_DIR = os.path.join(os.getcwd(), "assets", "final", "script_cache")
METADATA_CACHE_DIR = os.path.join(os.getcwd(), "assets", "final", "metadata_cache")
RECENT_TOPIC_LIMIT = 12
QUALITY_SCORE_THRESHOLD = 80
OPTIMIZER_SCORE_THRESHOLD = 0.68

FALLBACK_TOPICS = [
    "Why humans yawn",
    "How honey never spoils",
    "Why the sky changes color at sunset",
    "How the brain remembers faces",
    "Why ice floats on water",
]

HOOK_WORDS = (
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

PAYOFF_WORDS = (
    "that is why",
    "which is why",
    "in the end",
    "as a result",
    "finally",
    "so",
    "therefore",
    "this means",
)

SOUND_BY_MOOD = {
    "hook": "sharp hit, bass pulse",
    "context": "subtle ambient bed",
    "explain": "light ticking, soft riser",
    "reveal": "riser, whoosh",
    "turn": "quick whoosh, beat drop",
    "ending": "warm resolve hit",
}

EDIT_BY_MOOD = {
    "hook": "fast punch-in, hard cut",
    "context": "slow push-in, clean cut",
    "explain": "split zoom, kinetic text",
    "reveal": "glitch cut, flash frame",
    "turn": "whip pan, speed ramp",
    "ending": "hold frame, gentle fade",
}

CAMERA_BY_MOOD = {
    "hook": "tight close-up",
    "context": "medium shot",
    "explain": "slow push-in",
    "reveal": "dramatic zoom",
    "turn": "quick handheld move",
    "ending": "stable wide shot",
}

PACE_BY_MOOD = {
    "hook": "fast",
    "context": "medium",
    "explain": "medium",
    "reveal": "fast",
    "turn": "fast",
    "ending": "slow",
}

MOODS = ("hook", "context", "explain", "turn", "reveal", "ending")


def _get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Create a .env file or set the environment variable before running."
        )
    return genai.Client(api_key=api_key)


def _get_model():
    configured = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    model = LEGACY_MODEL_ALIASES.get(configured, configured)
    if model != configured:
        print(
            f"⚠️ GEMINI_MODEL '{configured}' is no longer in the current model catalogue; using '{model}'."
        )
    return model


def _normalize_topic(topic: str) -> str:
    return re.sub(r"\s+", " ", str(topic or "")).strip().lower()


def _cache_key(topic: str, lang: str) -> str:
    raw = f"{_normalize_topic(topic)}|{lang}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _metadata_cache_key(topic: str, narration: str) -> str:
    normalized_narration = re.sub(r"\s+", " ", narration or "").strip().lower()
    raw = f"{_normalize_topic(topic)}|{normalized_narration}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _cache_path(cache_dir: str, key: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{key}.json")


def _load_json_file(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_json_file(path: str, payload: dict) -> None:
    temp_path = f"{path}.tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def _load_topic_memory() -> List[str]:
    if not os.path.exists(TOPIC_MEMORY_FILE):
        return []
    try:
        with open(TOPIC_MEMORY_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, list):
            return [str(item).strip() for item in raw if str(item).strip()]
    except Exception:
        pass
    return []


def _save_topic_memory(topics: Iterable[str]) -> None:
    os.makedirs(os.path.dirname(TOPIC_MEMORY_FILE), exist_ok=True)
    unique: List[str] = []
    seen = set()
    for topic in topics:
        clean = str(topic).strip()
        if not clean:
            continue
        key = _normalize_topic(clean)
        if key in seen:
            continue
        seen.add(key)
        unique.append(clean)
    with open(TOPIC_MEMORY_FILE, "w", encoding="utf-8") as handle:
        json.dump(unique[-RECENT_TOPIC_LIMIT:], handle, ensure_ascii=False, indent=2)


def _remember_topic(topic: str) -> None:
    recent = _load_topic_memory()
    recent.append(str(topic).strip())
    _save_topic_memory(recent)


def _pick_fallback_topic(recent_topics: Iterable[str]) -> str:
    recent_keys = {_normalize_topic(topic) for topic in recent_topics}
    available = [topic for topic in FALLBACK_TOPICS if _normalize_topic(topic) not in recent_keys]
    if available:
        return random.choice(available)
    return random.choice(FALLBACK_TOPICS)


def _is_retryable(error):
    status = getattr(error, "code", None) or getattr(error, "status_code", None)
    if status in RETRYABLE_STATUSES:
        return True
    text = str(error)
    return any(str(code) in text for code in RETRYABLE_STATUSES)


def _retry_delay(error):
    match = re.search(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'", str(error))
    if not match:
        return None
    return min(float(match.group(1)) + 1, MAX_RETRY_WAIT)


def _generate(prompt, retries=4):
    client = _get_client()
    model = _get_model()

    for attempt in range(retries):
        try:
            return client.models.generate_content(model=model, contents=prompt)
        except Exception as e:
            if attempt == retries - 1 or not _is_retryable(e):
                raise
            wait = _retry_delay(e) or 2 ** (attempt + 1)
            print(f"   ⚠️ Gemini unavailable (attempt {attempt + 1}/{retries}). Retrying in {wait:.0f}s...")
            time.sleep(wait)


class ContentBrain:
    @staticmethod
    def _compact_text(value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    @staticmethod
    def _scene_label(index: int) -> str:
        labels = ("hook", "setup", "build", "turn", "reveal", "payoff", "ending", "finale")
        return labels[index] if index < len(labels) else f"beat_{index + 1}"

    @staticmethod
    def _best_mood(value: Any, index: int) -> str:
        mood = ContentBrain._compact_text(value).lower()
        if mood in MOODS:
            return mood
        return MOODS[min(index, len(MOODS) - 1)]

    @staticmethod
    def _derive_dialogue(text: str, mood: str) -> str:
        text = ContentBrain._compact_text(text)
        if not text:
            return ""
        if mood == "hook":
            return "Wait... what?"
        if mood == "turn":
            return "That changes everything."
        if mood == "reveal":
            return "No way — that is the twist."
        if mood == "ending":
            return "That is the part people remember."
        words = text.split()
        return " ".join(words[: min(12, len(words))])

    @staticmethod
    def _default_voiceover(text: str, dialogue: str) -> str:
        text = ContentBrain._compact_text(text)
        dialogue = ContentBrain._compact_text(dialogue)
        return text or dialogue

    @staticmethod
    def _scene_defaults(scene: Dict[str, Any], index: int) -> Dict[str, Any]:
        mood = ContentBrain._best_mood(scene.get("mood"), index)
        text = ContentBrain._compact_text(scene.get("text") or scene.get("voiceover") or scene.get("dialogue"))
        dialogue = ContentBrain._compact_text(scene.get("dialogue")) or ContentBrain._derive_dialogue(text, mood)
        voiceover = ContentBrain._compact_text(scene.get("voiceover")) or ContentBrain._default_voiceover(text, dialogue)
        captions = ContentBrain._compact_text(scene.get("captions") or scene.get("caption"))
        if not captions:
            captions = dialogue or voiceover or text
        captions = captions[:72]
        visual_1 = ContentBrain._compact_text(scene.get("visual_1"))
        visual_2 = ContentBrain._compact_text(scene.get("visual_2"))
        sound = ContentBrain._compact_text(scene.get("sound")) or SOUND_BY_MOOD.get(mood, SOUND_BY_MOOD["context"])
        edit = ContentBrain._compact_text(scene.get("edit")) or EDIT_BY_MOOD.get(mood, EDIT_BY_MOOD["context"])
        camera = ContentBrain._compact_text(scene.get("camera")) or CAMERA_BY_MOOD.get(mood, CAMERA_BY_MOOD["context"])
        pace = ContentBrain._compact_text(scene.get("pace")) or PACE_BY_MOOD.get(mood, "medium")
        beat = ContentBrain._compact_text(scene.get("beat")) or ContentBrain._scene_label(index)
        hook = ContentBrain._compact_text(scene.get("hook")) or ContentBrain._scene_label(index)
        action = ContentBrain._compact_text(scene.get("action")) or beat
        return {
            "id": index + 1,
            "beat": beat,
            "hook": hook,
            "mood": mood,
            "pace": pace,
            "text": text,
            "voiceover": voiceover,
            "dialogue": dialogue,
            "captions": captions,
            "visual_1": visual_1,
            "visual_2": visual_2,
            "sound": sound,
            "edit": edit,
            "camera": camera,
            "action": action,
        }

    @staticmethod
    def _sanitize(script_data: Any) -> List[Dict[str, Any]]:
        if isinstance(script_data, dict):
            candidate = script_data.get("scenes") or script_data.get("script") or script_data.get("items") or []
        else:
            candidate = script_data

        if not isinstance(candidate, list):
            return []

        scenes: List[Dict[str, Any]] = []
        for scene in candidate:
            if not isinstance(scene, dict):
                continue
            coerced = ContentBrain._scene_defaults(scene, len(scenes))
            if not coerced["text"]:
                continue
            if not coerced["visual_1"] or not coerced["visual_2"]:
                continue
            if not coerced["voiceover"]:
                coerced["voiceover"] = coerced["text"]
            scenes.append(coerced)

        return scenes

    @staticmethod
    def _is_valid_script(script_data) -> bool:
        if not isinstance(script_data, list) or len(script_data) < 6:
            return False
        for scene in script_data:
            if not isinstance(scene, dict):
                return False
            if not str(scene.get("text", "")).strip():
                return False
            if not str(scene.get("voiceover", "") or scene.get("text", "")).strip():
                return False
            if not str(scene.get("visual_1", "")).strip() or not str(scene.get("visual_2", "")).strip():
                return False
            if not str(scene.get("captions", "")).strip():
                return False
            if not str(scene.get("sound", "")).strip() or not str(scene.get("edit", "")).strip() or not str(scene.get("camera", "")).strip():
                return False
        return True

    @staticmethod
    def _is_valid_metadata(metadata) -> bool:
        if not isinstance(metadata, dict):
            return False
        title = str(metadata.get("title", "")).strip()
        description = str(metadata.get("description", "")).strip()
        tags = metadata.get("tags")
        return bool(title) and bool(description) and isinstance(tags, list)

    @staticmethod
    def _quality_summary(quality: Dict[str, Any]) -> str:
        score = quality.get("score", 0)
        status = quality.get("status", "blocked")
        issues = quality.get("issues", []) or []
        issue_text = ", ".join(issues[:8]) if issues else "none"
        return f"score={score}, status={status}, issues={issue_text}"

    @staticmethod
    def _optimizer_summary(optimizer: Any) -> str:
        if optimizer is None:
            return "score=0.000"
        return (
            f"hook={optimizer.hook:.3f}, clarity={optimizer.clarity:.3f}, "
            f"retention_risk={optimizer.retention_risk:.3f}, visual_variety={optimizer.visual_variety:.3f}, "
            f"total={optimizer.total:.3f}"
        )

    @staticmethod
    def _revision_prompt(topic: str, lang_instruction: str, prior_script: List[Dict[str, Any]], quality: Dict[str, Any]) -> str:
        issues = quality.get("issues", []) or []
        issue_block = "\n".join(f"- {issue}" for issue in issues) or "- none"
        return f"""
You are the lead Shorts director, scriptwriter, sound designer, and editor.
Topic: {topic}

Fix the previous draft so it genuinely competes with top YouTube Shorts in this niche.

Quality issues:
{issue_block}

Rules:
- Write strictly in {lang_instruction}.
- Produce 6 to 8 scenes only.
- The first scene must be an immediate hook.
- Every scene must include: text, voiceover, dialogue, captions, visual_1, visual_2, sound, edit, camera, mood, pace.
- Keep captions short and punchy.
- Make the story feel like a mini-episode with setup, escalation, reveal, and payoff.
- No robotic narration, filler, or static stickman-style scenes.
- visual_1 and visual_2 must be literal stock search terms in English.
- Return ONLY strict JSON as an array of scene objects.

Previous draft:
{json.dumps(prior_script, ensure_ascii=False)}
""".strip()

    @staticmethod
    def _metadata_summary(quality: Dict[str, Any]) -> str:
        score = quality.get("score", 0)
        status = quality.get("status", "blocked")
        issues = quality.get("issues", []) or []
        issue_text = ", ".join(issues[:8]) if issues else "none"
        return f"score={score}, status={status}, issues={issue_text}"

    @staticmethod
    def _metadata_revision_prompt(topic: str, narration: str, prior_metadata: Dict[str, Any], quality: Dict[str, Any]) -> str:
        issues = quality.get("issues", []) or []
        issue_block = "\n".join(f"- {issue}" for issue in issues) or "- none"
        return f"""
You are the metadata strategist for a high-retention YouTube Shorts channel.
Topic: {topic}
Narration: {narration}

Improve the current metadata so it is more clickable and searchable.

Current metadata issues:
{issue_block}

Rules:
- Return only strict JSON.
- title: 40-80 characters, curiosity-driven, no spam punctuation.
- description: 2-3 clear sentences, then a blank line, then "#Shorts".
- tags: 8-12 lowercase search keywords.

Current draft:
{json.dumps(prior_metadata, ensure_ascii=False)}
""".strip()

    def get_trending_topic(self):
        recent_topics = _load_topic_memory()
        recent_block = "\n".join(f"- {topic}" for topic in recent_topics[-RECENT_TOPIC_LIMIT:]) or "- none"
        prompt = (
            "Give me 3 specific, viral, and engaging topic candidates for a Short Documentary. "
            "They should be engaging did-you-know facts or fun, intriguing ideas. "
            "Return ONLY strict JSON as a list of strings. Avoid repeating these recent topics if possible:\n"
            f"{recent_block}\n"
            "Return only JSON, no markdown."
        )
        try:
            response = _generate(prompt)
            raw_text = (response.text or "").strip().replace("```json", "").replace("```", "").strip()
            candidates: List[str] = []
            parsed = None
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                except Exception:
                    parsed = None

            if isinstance(parsed, list):
                candidates = [str(item).strip() for item in parsed if str(item).strip()]
            elif raw_text:
                candidates = [line.strip("-• \t") for line in raw_text.splitlines() if line.strip()]
                if not candidates:
                    candidates = [raw_text]

            ranked = rank_topics(candidates, recent_topics)
            if ranked:
                topic = ranked[0]["topic"]
                if topic:
                    print(f"🎯 Selected Topic: {topic}")
                    _remember_topic(topic)
                    return topic

            if candidates:
                topic = candidates[0]
                if _normalize_topic(topic) not in {_normalize_topic(t) for t in recent_topics}:
                    print(f"🎯 Selected Topic: {topic}")
                    _remember_topic(topic)
                    return topic
        except Exception as e:
            print(f"   ⚠️ Topic selection failed: {e}. Using fallback topic.")

        topic = _pick_fallback_topic(recent_topics)
        print(f"🎯 Selected Topic: {topic}")
        _remember_topic(topic)
        return topic

    def _score_script(self, script_data):
        return ContentQualityScorer.score_script(script_data)

    def _score_content(self, script_data):
        return score_content_script(script_data)

    def _score_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(metadata, dict):
            return {"score": 0, "status": "blocked", "issues": ["missing_metadata"]}

        score = 100
        issues: List[str] = []

        title = str(metadata.get("title", "")).strip()
        description = str(metadata.get("description", "")).strip()
        tags = metadata.get("tags") or []

        if len(title) < 20:
            score -= 15
            issues.append("weak_title")
        if len(title) > 80:
            score -= 10
            issues.append("title_too_long")
        if not any(word in title.lower() for word in ("why", "how", "secret", "never", "impossible", "discovered")):
            score -= 10
            issues.append("weak_title_hook")

        if len(description) < 60:
            score -= 10
            issues.append("short_description")
        if "#shorts" not in description.lower():
            score -= 10
            issues.append("missing_shorts")
        if description.count(".") + description.count("!") + description.count("?") < 2:
            score -= 5
            issues.append("thin_description")

        if not isinstance(tags, list) or not tags:
            score -= 15
            issues.append("missing_tags")
        else:
            if len(tags) < 8:
                score -= 10
                issues.append("too_few_tags")
            if len(tags) > 12:
                score -= 5
                issues.append("too_many_tags")
            if any(str(tag).strip() != str(tag).strip().lower() for tag in tags):
                score -= 5
                issues.append("tags_not_lowercase")

        score = max(0, score)
        return {
            "score": score,
            "status": "passed" if score >= 70 else "blocked",
            "issues": issues,
        }

    def _fallback_script(self, topic: str, lang: str) -> List[Dict[str, Any]]:
        if lang == "pt-BR":
            outline = [
                {
                    "text": f"Por que {topic.lower()} parece simples... até você olhar de perto?",
                    "voiceover": f"Por que {topic.lower()} parece simples... até você olhar de perto?",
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
            return self._sanitize(outline)

        outline = [
            {
                "text": f"Why does {topic.lower()} feel impossible at first?",
                "voiceover": f"Why does {topic.lower()} feel impossible at first?",
                "dialogue": "Wait... what is going on?",
                "captions": "Unexpected hook",
                "visual_1": "surprised face close up",
                "visual_2": "dramatic reveal close up",
                "mood": "hook",
            },
            {
                "text": f"The first clue is smaller than most people notice.",
                "voiceover": f"The first clue is smaller than most people notice.",
                "dialogue": "That tiny detail matters.",
                "captions": "Tiny clue",
                "visual_1": "small detail macro",
                "visual_2": "person inspecting object",
                "mood": "context",
            },
            {
                "text": "Then the pattern starts to grow and the story changes fast.",
                "voiceover": "Then the pattern starts to grow and the story changes fast.",
                "dialogue": "Now it is getting serious.",
                "captions": "Pattern grows",
                "visual_1": "growing pattern graphic",
                "visual_2": "fast motion streaks",
                "mood": "explain",
            },
            {
                "text": "That is where the twist makes everything click together.",
                "voiceover": "That is where the twist makes everything click together.",
                "dialogue": "That changes everything.",
                "captions": "The twist",
                "visual_1": "light bulb moment",
                "visual_2": "story twist reveal",
                "mood": "turn",
            },
            {
                "text": "The final result is simple, sharp, and memorable.",
                "voiceover": "The final result is simple, sharp, and memorable.",
                "dialogue": "Now it makes sense.",
                "captions": "Simple payoff",
                "visual_1": "clear summary graphic",
                "visual_2": "satisfied reaction",
                "mood": "reveal",
            },
            {
                "text": "That is the reason people keep watching until the end.",
                "voiceover": "That is the reason people keep watching until the end.",
                "dialogue": "And that is the point.",
                "captions": "Keep watching",
                "visual_1": "watching till end",
                "visual_2": "final punch line",
                "mood": "ending",
            },
        ]
        return self._sanitize(outline)

    def generate_script(self, topic, lang="pt-BR"):
        """Generates a structured JSON script with rich Shorts cues."""
        cache_key = _cache_key(topic, lang)
        cache_path = _cache_path(SCRIPT_CACHE_DIR, cache_key)
        cached = _load_json_file(cache_path)
        if cached and self._is_valid_script(cached.get("script")):
            cached_quality = cached.get("quality") or self._score_script(cached["script"])
            cached_content = cached.get("content_score")
            if cached_content is None:
                cached_content = self._score_content(cached["script"])
            elif isinstance(cached_content, dict):
                from types import SimpleNamespace
                cached_content = SimpleNamespace(**cached_content)
            if cached_quality.get("status") == "passed" and cached_content.total >= OPTIMIZER_SCORE_THRESHOLD:
                print(f"♻️ Reusing cached script for {lang}: {topic}")
                return cached["script"]
            print(
                f"   ⚠️ Cached script blocked ({self._quality_summary(cached_quality)}; {self._optimizer_summary(cached_content)}). Regenerating."
            )

        lang_instruction = "Strictly in PORTUGUESE (Brasil)" if lang == "pt-BR" else "Strictly in ENGLISH"
        print(f"📝 Writing script in {lang} for: {topic}...")
        base_prompt = f"""
You are the lead Shorts director, scriptwriter, sound designer, and editor.
Topic: {topic}

Write a video package that can compete with top Shorts in the same niche.

Rules:
- Write strictly in {lang_instruction}.
- Produce 6 to 8 scenes only.
- Make the first scene an immediate hook.
- Every scene must include all of these fields:
  id, mood, pace, text, voiceover, dialogue, captions, visual_1, visual_2, sound, edit, camera, beat, action.
- The story must feel like a mini-episode with setup, escalation, reveal, and payoff.
- voiceover should be natural and spoken aloud.
- dialogue should feel human and punchy.
- captions must be short and catchy.
- sound, edit, and camera must be specific.
- visual_1 and visual_2 must be literal stock-search terms in English.
- No robotic narration, filler, or static stickman-style scenes.
- Return ONLY strict JSON as an array of scene objects.

Suggested energy arc:
Hook -> Setup -> Escalation -> Turn -> Reveal -> Payoff -> Ending
""".strip()

        prompt = base_prompt
        best_script = None
        best_quality = None
        best_content = None

        for attempt in range(4):
            try:
                response = _generate(prompt)
                clean_text = (response.text or "").replace("```json", "").replace("```", "").strip()
                script_data = json.loads(clean_text)
                script_data = self._sanitize(script_data)
                if not script_data or not self._is_valid_script(script_data):
                    print(f"   ⚠️ Script had no usable scenes (attempt {attempt + 1}/4).")
                    continue

                quality = self._score_script(script_data)
                content_score = self._score_content(script_data)
                best_script = script_data
                best_quality = quality
                best_content = content_score

                if quality.get("status") == "passed" and content_score.total >= OPTIMIZER_SCORE_THRESHOLD:
                    _save_json_file(
                        cache_path,
                        {"script": script_data, "quality": quality, "content_score": content_score.__dict__},
                    )
                    print(
                        f"✅ Script passed quality gate ({self._quality_summary(quality)}; {self._optimizer_summary(content_score)})."
                    )
                    record_topic_event(
                        topic,
                        stage="script",
                        script_quality=quality,
                        content_score=content_score,
                    )
                    return script_data

                print(
                    f"   ⚠️ Quality gate blocked script (attempt {attempt + 1}/4; {self._quality_summary(quality)}; {self._optimizer_summary(content_score)})."
                )
                prompt = self._revision_prompt(topic, lang_instruction, script_data, quality)

            except Exception as e:
                print(f"   ⚠️ Invalid script response (attempt {attempt + 1}/4): {e}")

        if best_script and best_quality and best_content:
            print("   ⚠️ Falling back to best available draft after quality retries.")
            _save_json_file(
                cache_path,
                {"script": best_script, "quality": best_quality, "content_score": best_content.__dict__},
            )
            record_topic_event(
                topic,
                stage="script",
                script_quality=best_quality,
                content_score=best_content,
            )
            return best_script

        print("   ⚠️ Falling back to evergreen script template.")
        fallback_script = self._fallback_script(topic=topic, lang=lang)
        fallback_quality = self._score_script(fallback_script)
        fallback_content = self._score_content(fallback_script)
        _save_json_file(
            cache_path,
            {"script": fallback_script, "quality": fallback_quality, "content_score": fallback_content.__dict__},
        )
        record_topic_event(
            topic,
            stage="script",
            script_quality=fallback_quality,
            content_score=fallback_content,
        )
        return fallback_script

    def generate_metadata(self, topic, script_data):
        """Writes the YouTube title, description and tags for a finished short."""
        narration = " ".join(
            scene.get("voiceover") or scene.get("text")
            for scene in script_data
            if isinstance(scene, dict) and (scene.get("voiceover") or scene.get("text"))
        )
        cache_key = _metadata_cache_key(topic, narration)
        cache_path = _cache_path(METADATA_CACHE_DIR, cache_key)

        cached = _load_json_file(cache_path)
        if cached and self._is_valid_metadata(cached):
            cached_quality = cached.get("quality") or self._score_metadata(cached)
            if cached_quality.get("status") == "passed":
                print(f"♻️ Reusing cached metadata for: {topic}")
                return cached
            print(
                f"   ⚠️ Cached metadata blocked by quality gate ({self._metadata_summary(cached_quality)}). Regenerating."
            )

        prompt = f"""
Write YouTube Shorts metadata for this video.

Topic: {topic}
Narration: {narration}

Rules:
- title: under 80 characters, curiosity-driven, no spam punctuation.
- description: 2-3 clear sentences, then a blank line, then "#Shorts".
- tags: 8-12 lowercase search keywords.

Return ONLY strict JSON:
{{"title": "...", "description": "...", "tags": ["...", "..."]}}
""".strip()

        fallback = {
            "title": topic[:80],
            "description": f"{topic}\n\n#Shorts",
            "tags": [],
        }

        best_metadata = None
        best_quality = None
        prompt_in = prompt

        for attempt in range(4):
            try:
                response = _generate(prompt_in)
                clean_text = (response.text or "").replace("```json", "").replace("```", "").strip()
                metadata = json.loads(clean_text)
            except Exception as e:
                print(f"   ⚠️ Metadata generation failed (attempt {attempt + 1}/4): {e}")
                continue

            if not self._is_valid_metadata(metadata):
                print("   ⚠️ Metadata had no usable title. Regenerating.")
                continue

            tags = metadata.get("tags") or []
            if not isinstance(tags, list):
                tags = []

            description = str(metadata.get("description", "")).strip() or fallback["description"]
            if "#Shorts" not in description:
                description = f"{description}\n\n#Shorts"

            result = {
                "title": str(metadata["title"]).strip(),
                "description": description,
                "tags": [str(tag).strip() for tag in tags if str(tag).strip()],
            }
            quality = self._score_metadata(result)
            best_metadata = result
            best_quality = quality

            if quality.get("status") == "passed":
                _save_json_file(
                    cache_path,
                    {
                        "title": result["title"],
                        "description": result["description"],
                        "tags": result["tags"],
                        "quality": quality,
                    },
                )
                print(f"✅ Metadata passed quality gate ({self._metadata_summary(quality)}).")
                record_topic_event(
                    topic,
                    stage="metadata",
                    metadata_quality=quality,
                )
                return result

            print(
                f"   ⚠️ Metadata blocked by quality gate (attempt {attempt + 1}/4; {self._metadata_summary(quality)})."
            )
            prompt_in = self._metadata_revision_prompt(topic, narration, result, quality)

        if best_metadata and best_quality:
            print("   ⚠️ Falling back to best available metadata draft after quality retries.")
            _save_json_file(
                cache_path,
                {
                    "title": best_metadata["title"],
                    "description": best_metadata["description"],
                    "tags": best_metadata["tags"],
                    "quality": best_quality,
                },
            )
            record_topic_event(
                topic,
                stage="metadata",
                metadata_quality=best_quality,
            )
            return best_metadata

        print("   ⚠️ Metadata generation failed repeatedly. Using fallback metadata.")
        fallback_quality = self._score_metadata(fallback)
        _save_json_file(
            cache_path,
            {
                "title": fallback["title"],
                "description": fallback["description"],
                "tags": fallback["tags"],
                "quality": fallback_quality,
            },
        )
        record_topic_event(
            topic,
            stage="metadata",
            metadata_quality=fallback_quality,
        )
        return fallback
