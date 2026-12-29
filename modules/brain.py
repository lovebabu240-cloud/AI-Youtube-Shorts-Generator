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
QUALITY_SCORE_THRESHOLD = 70
OPTIMIZER_SCORE_THRESHOLD = 0.55

FALLBACK_TOPICS = [
    "Why humans yawn",
    "How honey never spoils",
    "Why the sky changes color at sunset",
    "How the brain remembers faces",
    "Why ice floats on water",
]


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
    return re.sub(r"\s+", " ", str(topic or "").strip().lower())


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
    def _is_valid_script(script_data) -> bool:
        if not isinstance(script_data, list) or not script_data:
            return False
        for scene in script_data:
            if not isinstance(scene, dict):
                return False
            if not str(scene.get("text", "")).strip():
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
You are the lead scriptwriter for a high-retention YouTube Shorts channel.
Topic: {topic}

Fix the previous draft so it passes the quality gate.

Quality issues:
{issue_block}

Rules:
- Write strictly in {lang_instruction}.
- Keep the perspective in 3rd person.
- Produce 8 to 9 scenes.
- The hook must be immediate and curiosity-driven.
- Every scene must include both visual_1 and visual_2.
- Avoid filler, generic openings, and weak scenes.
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
    def _metadata_revision_prompt(
        topic: str,
        narration: str,
        prior_metadata: Dict[str, Any],
        quality: Dict[str, Any],
    ) -> str:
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
        """
        In a full build, this would scrape Google Trends or Twitter.
        For unattended runs, a local fallback topic is used whenever Gemini fails.
        The chosen topic is remembered so the next runs avoid repeating it.
        """
        recent_topics = _load_topic_memory()
        recent_block = "\n".join(f"- {topic}" for topic in recent_topics[-RECENT_TOPIC_LIMIT:]) or "- none"
        prompt = (
            "Give me 3 specific, viral, and engaging topic candidates for a Short Documentary. "
            "They should be engaging did-you-know facts or fun, intriguing news ideas. "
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

    def generate_script(self, topic, lang="pt-BR"):
        """
        Generates a structured JSON script with visual cues.
        Falls back to a static evergreen script if the model fails or returns bad JSON.
        """
        cache_key = _cache_key(topic, lang)
        cache_path = _cache_path(SCRIPT_CACHE_DIR, cache_key)
        cached = _load_json_file(cache_path)
        if cached and self._is_valid_script(cached.get("script")):
            cached_quality = cached.get("quality")
            if not cached_quality:
                cached_quality = self._score_script(cached["script"])
            cached_content = cached.get("content_score")
            if cached_content is None:
                cached_content = self._score_content(cached["script"])
            if cached_quality.get("status") == "passed" and cached_content.total >= OPTIMIZER_SCORE_THRESHOLD:
                print(f"♻️ Reusing cached script for {lang}: {topic}")
                return cached["script"]
            print(
                f"   ⚠️ Cached script blocked ({self._quality_summary(cached_quality)}; {self._optimizer_summary(cached_content)}). Regenerating."
            )

        lang_instruction = "Strictly in PORTUGUESE (Brasil)" if lang == "pt-BR" else "Strictly in ENGLISH"
        print(f"📝 Writing script in {lang} for: {topic}...")
        base_prompt = f"""
You are the lead scriptwriter for a high-retention "Edutainment" YouTube Shorts channel.
Topic: {topic}

### GOAL:
Create a script where every sentence has a "Visual Switch".
To keep retention high, we need TWO different stock videos for every single scene.

### 1. SCRIPT REQUIREMENTS (The Voiceover):
- **Language:** Write the text strictly in {lang_instruction}.
- **Perspective:** Strictly **3rd Person** ("Scientists found..." / "Cientistas descobriram...").
- **Tone:** Engaging, fast-paced, logical. No fluff.
- **Structure:** 8-9 Scenes total.
- **Flow:** Hook -> Context -> Mechanism (How it works) -> Twist -> Outro.

### 2. VISUAL REQUIREMENTS (Dual Visuals):
- For EVERY scene, provide TWO distinct search terms in **ENGLISH** (Pexels works best in English):
  - **visual_1:** Matches the *start* of the sentence.
  - **visual_2:** Matches the *end* of the sentence or provides a reaction/context.
- **Strictly Literal:** If the text is "The economy crashed," do NOT search "sad man". Search "Stock market red chart".

### OUTPUT FORMAT (Strict JSON):
[
    {{
        "id": 1,
        "text": "In 1995, fourteen wolves were released into Yellowstone Park, and they changed the rivers.",
        "visual_1": "wolves running snow aerial",
        "visual_2": "river flowing forest drone",
        "mood": "intriguing"
    }},
    {{
        "id": 2,
        "text": "It sounds impossible, but the biology is actually simple math.",
        "visual_1": "person shocked looking at camera",
        "visual_2": "blackboard math equations chalk",
        "mood": "educational"
    }}
]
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
            scene["text"] for scene in script_data if isinstance(scene, dict) and scene.get("text")
        )
        cache_key = _metadata_cache_key(topic, narration)
        cache_path = _cache_path(METADATA_CACHE_DIR, cache_key)

        cached = _load_json_file(cache_path)
        if cached and self._is_valid_metadata(cached):
            cached_quality = cached.get("quality")
            if not cached_quality:
                cached_quality = self._score_metadata(cached)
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
- "title": under 80 characters, curiosity-driven, no clickbait punctuation spam.
- "description": 2-3 sentences summarizing the video, then a blank line, then "#Shorts".
- "tags": 8-12 lowercase search keywords, no "#" prefix.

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
                _save_json_file(cache_path, {"title": result["title"], "description": result["description"], "tags": result["tags"], "quality": quality})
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

    @staticmethod
    def _sanitize(script_data):
        if not isinstance(script_data, list):
            print(f"   ⚠️ Expected a list of scenes, got {type(script_data).__name__}.")
            return None

        scenes: List[Dict[str, Any]] = []
        for raw in script_data:
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("text", "")).strip()
            if not text:
                continue
            scene = dict(raw)
            scene["text"] = text
            scene["id"] = len(scenes) + 1
            scenes.append(scene)

        return scenes or None

    @staticmethod
    def _fallback_script(topic, lang="pt-BR"):
        topic_text = str(topic or "evergreen facts").strip()
        is_pt = lang == "pt-BR"
        scenes = [
            {
                "id": 1,
                "text": (
                    f"Todo mundo acha {topic_text} simples, mas existe um detalhe que muda tudo."
                    if is_pt
                    else f"Everyone thinks {topic_text} is simple, but one detail changes everything."
                ),
                "visual_1": "person surprised closeup",
                "visual_2": "fast transition abstract motion",
                "mood": "hook",
            },
            {
                "id": 2,
                "text": (
                    "Na superfície, tudo parece normal, mas a história real começa antes do que se imagina."
                    if is_pt
                    else "On the surface, everything looks normal, but the real story starts earlier than most people think."
                ),
                "visual_1": "city street daytime",
                "visual_2": "timeline animation concept",
                "mood": "context",
            },
            {
                "id": 3,
                "text": (
                    "Quando os detalhes certos se conectam, o resultado muda completamente."
                    if is_pt
                    else "When the right details connect, the outcome changes completely."
                ),
                "visual_1": "hands connecting puzzle pieces",
                "visual_2": "data chart moving upward",
                "mood": "explain",
            },
            {
                "id": 4,
                "text": (
                    "É aí que o assunto deixa de ser curioso e vira realmente importante."
                    if is_pt
                    else "That is when the topic stops being curious and starts becoming important."
                ),
                "visual_1": "news headline scrolling",
                "visual_2": "serious face closeup",
                "mood": "turn",
            },
            {
                "id": 5,
                "text": (
                    "O ponto principal funciona por um mecanismo simples, mas contraintuitivo."
                    if is_pt
                    else "The main idea works through a simple but counterintuitive mechanism."
                ),
                "visual_1": "science lab microscope",
                "visual_2": "simple animation diagram",
                "mood": "mechanism",
            },
            {
                "id": 6,
                "text": (
                    "Por isso, a maioria das pessoas entende só a metade da história."
                    if is_pt
                    else "That is why most people only understand half of the story."
                ),
                "visual_1": "confused crowd",
                "visual_2": "split screen comparison",
                "mood": "contrast",
            },
            {
                "id": 7,
                "text": (
                    "Quando se observa com atenção, a resposta fica muito mais clara."
                    if is_pt
                    else "When it is looked at closely, the answer becomes much clearer."
                ),
                "visual_1": "magnifying glass over text",
                "visual_2": "bright reveal light",
                "mood": "reveal",
            },
            {
                "id": 8,
                "text": (
                    "No fim, o que parecia pequeno na verdade explica muita coisa."
                    if is_pt
                    else "In the end, what seemed small actually explains a lot."
                ),
                "visual_1": "small object in large room",
                "visual_2": "big picture montage",
                "mood": "ending",
            },
        ]
        return scenes


if __name__ == "__main__":
    brain = ContentBrain()
    topic = brain.get_trending_topic()
    script = brain.generate_script(topic)

    with open("script.json", "w", encoding="utf-8") as f:
        json.dump(script, f, ensure_ascii=False, indent=4)
        print("✅ Script saved to script.json")