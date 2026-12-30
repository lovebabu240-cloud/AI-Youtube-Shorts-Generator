import os
import random
import hashlib
import time
import re
from typing import Iterable, List, Optional

import ffmpeg
import requests
from dotenv import load_dotenv


MAX_SEARCH_RETRIES = 3
MAX_DOWNLOAD_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.5


class AssetManager:
    def __init__(self):
        load_dotenv()
        self.api_key = os.getenv("PEXELS_API_KEY")
        if not self.api_key:
            print("⚠️ PEXELS_API_KEY is not set. Visual fallback clips will be used when stock search is unavailable.")
        self.base_url = "https://api.pexels.com/videos/search"
        self.headers = {"Authorization": self.api_key} if self.api_key else {}

        self.assets_dir = os.path.join(os.getcwd(), "assets", "video_clips")
        os.makedirs(self.assets_dir, exist_ok=True)
        self.placeholder_path = os.path.join(self.assets_dir, "_fallback_placeholder.mp4")

    @staticmethod
    def _backoff_delay(attempt: int) -> float:
        return (BACKOFF_BASE_SECONDS ** attempt) + random.uniform(0, 0.5)

    @staticmethod
    def _choose_video_file(video_files):
        """Pick the largest usable file from a Pexels video payload."""
        usable = []
        for video_file in video_files or []:
            if not isinstance(video_file, dict):
                continue
            link = video_file.get("link")
            if not link:
                continue
            width = video_file.get("width") or 0
            height = video_file.get("height") or 0
            usable.append((width * height, link))

        if not usable:
            return None

        usable.sort(key=lambda item: item[0], reverse=True)
        return usable[0][1]

    def _ensure_placeholder_clip(self, duration: float = 8.0):
        """Create a reusable black fallback clip if stock footage is unavailable."""
        if os.path.exists(self.placeholder_path):
            if self._is_usable_video_file(self.placeholder_path):
                return self.placeholder_path
            print("      ⚠️ Cached fallback placeholder is invalid. Regenerating.")
            try:
                os.remove(self.placeholder_path)
            except OSError as exc:
                print(f"      ❌ Could not remove invalid fallback placeholder: {exc}")
                return None

        try:
            source = ffmpeg.input(
                f"color=c=black:s=1080x1920:r=30:d={max(1.0, duration):.1f}",
                f="lavfi",
            )
            (
                ffmpeg.output(
                    source,
                    self.placeholder_path,
                    vcodec="libx264",
                    pix_fmt="yuv420p",
                    movflags="faststart",
                )
                .run(overwrite_output=True, quiet=True)
            )
            if not self._is_usable_video_file(self.placeholder_path):
                try:
                    os.remove(self.placeholder_path)
                except OSError:
                    pass
                raise ValueError("Generated fallback placeholder failed video validation")
            return self.placeholder_path
        except Exception as e:
            print(f"      ⚠️ Could not create fallback placeholder clip: {e}")
            return None

    @staticmethod
    def _is_usable_video_file(path):
        if not isinstance(path, str) or not os.path.isfile(path):
            return False
        try:
            if os.path.getsize(path) <= 0:
                return False
            probe = ffmpeg.probe(path)
            streams = probe.get("streams") or []
            duration = float((probe.get("format") or {}).get("duration") or 0)
            return duration > 0 and any(stream.get("codec_type") == "video" for stream in streams)
        except Exception:
            return False

    @staticmethod
    def _clean_text(value: object) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    @staticmethod
    def _unique_nonempty(items: Iterable[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for item in items:
            clean = AssetManager._clean_text(item)
            if not clean:
                continue
            key = clean.casefold()
            if key in seen:
                continue
            seen.add(key)
            out.append(clean)
        return out

    @staticmethod
    def _compact_query(text: str, limit: int = 6) -> str:
        words = [word for word in re.split(r"\s+", AssetManager._clean_text(text)) if word]
        if not words:
            return ""
        return " ".join(words[:limit])

    def _build_scene_queries(self, scene: dict) -> List[str]:
        """Build richer Pexels queries from the full scene context."""
        visual_1 = self._clean_text(scene.get("visual_1"))
        visual_2 = self._clean_text(scene.get("visual_2"))
        text = self._clean_text(scene.get("voiceover") or scene.get("text"))
        dialogue = self._clean_text(scene.get("dialogue"))
        captions = self._clean_text(scene.get("captions") or scene.get("caption"))
        mood = self._clean_text(scene.get("mood"))
        beat = self._clean_text(scene.get("beat") or scene.get("hook"))

        compact_text = self._compact_query(text, 7)
        compact_dialogue = self._compact_query(dialogue, 5)
        compact_caption = self._compact_query(captions, 5)
        compact_mood = self._compact_query(mood, 2)
        compact_beat = self._compact_query(beat, 3)

        candidates = [
            visual_1,
            visual_2,
            f"{visual_1} {compact_mood}".strip(),
            f"{visual_2} {compact_mood}".strip(),
            f"{visual_1} {compact_caption}".strip(),
            f"{visual_2} {compact_caption}".strip(),
            f"{compact_text} {visual_1}".strip(),
            f"{compact_text} {visual_2}".strip(),
            f"{compact_dialogue} {compact_mood}".strip(),
            f"{compact_beat} {visual_1}".strip(),
            f"{compact_beat} {visual_2}".strip(),
            compact_text,
            compact_dialogue,
            compact_caption,
            compact_mood,
        ]

        return self._unique_nonempty(candidates)

    def search_video(self, query, duration_min=4, _depth=0):
        """
        Searches Pexels for a portrait video matching the query.
        Returns the download URL or None.
        """
        if not query:
            return None

        if not self.api_key:
            return None

        query = self._clean_text(query)
        if not query:
            return None

        print(f"   🔍 Searching Pexels for: '{query}'...")

        params = {
            "query": query,
            "per_page": 5,
            "orientation": "portrait",
            "size": "medium",
        }

        last_error = None
        for attempt in range(MAX_SEARCH_RETRIES):
            try:
                response = requests.get(
                    self.base_url,
                    headers=self.headers,
                    params=params,
                    timeout=10,
                )
                if response.status_code != 200:
                    last_error = f"API Error: {response.status_code}"
                    print(f"      ⚠️ {last_error}")
                    if response.status_code in {429, 500, 502, 503, 504} and attempt < MAX_SEARCH_RETRIES - 1:
                        time.sleep(self._backoff_delay(attempt + 1))
                        continue
                    return None

                data = response.json()
                videos = data.get("videos") or []
                if not videos:
                    if _depth < 1 and " " in query:
                        simple_query = query.split()[-1].strip()
                        if simple_query and simple_query != query:
                            print(f"      ⚠️ No results. Retrying with '{simple_query}'...")
                            return self.search_video(simple_query, duration_min=duration_min, _depth=_depth + 1)
                    return None

                valid_videos = []
                for video in videos:
                    if not isinstance(video, dict):
                        continue
                    if (video.get("duration") or 0) >= duration_min:
                        valid_videos.append(video)

                if not valid_videos:
                    valid_videos = [video for video in videos if isinstance(video, dict)]

                if not valid_videos:
                    return None

                selected_video = random.choice(valid_videos)
                download_link = self._choose_video_file(selected_video.get("video_files"))
                if download_link:
                    return download_link

                last_error = "No usable video file link returned by Pexels"
                print(f"      ⚠️ {last_error}")
                return None

            except (requests.RequestException, ValueError) as e:
                last_error = str(e)
                print(f"      ❌ Error searching Pexels (attempt {attempt + 1}/{MAX_SEARCH_RETRIES}): {e}")
                if attempt < MAX_SEARCH_RETRIES - 1:
                    time.sleep(self._backoff_delay(attempt + 1))
                    continue
                return None
            except Exception as e:
                last_error = str(e)
                print(f"      ❌ Error searching Pexels: {e}")
                return None

        if last_error:
            print(f"      ❌ Search exhausted: {last_error}")
        return None

    def _get_cached_video(self, filename):
        """Return an intact local stock clip without making a Pexels API request."""
        save_path = os.path.join(self.assets_dir, filename)
        if not os.path.exists(save_path):
            return None
        if self._is_usable_video_file(save_path):
            return save_path

        print(f"      ⚠️ Cached video {filename} is invalid. Re-downloading.")
        try:
            os.remove(save_path)
        except OSError as exc:
            print(f"      ❌ Could not remove invalid cached video {filename}: {exc}")
        return None

    def download_video(self, url, filename):
        """
        Downloads the video content to a local file.
        Uses a temporary file so failed downloads do not leave corrupt partials.
        """
        save_path = os.path.join(self.assets_dir, filename)
        temp_path = f"{save_path}.part"

        cached_path = self._get_cached_video(filename)
        if cached_path:
            return cached_path

        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            return None

        for attempt in range(MAX_DOWNLOAD_RETRIES):
            try:
                with requests.get(url, stream=True, timeout=15) as r:
                    r.raise_for_status()
                    with open(temp_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                os.replace(temp_path, save_path)
                if not self._is_usable_video_file(save_path):
                    try:
                        os.remove(save_path)
                    except OSError:
                        pass
                    raise ValueError(f"Downloaded file {filename} failed video integrity validation.")
                return save_path
            except Exception as e:
                print(f"      ❌ Error downloading {filename} (attempt {attempt + 1}/{MAX_DOWNLOAD_RETRIES}): {e}")
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except OSError:
                    pass
                if attempt < MAX_DOWNLOAD_RETRIES - 1:
                    time.sleep(self._backoff_delay(attempt + 1))
                    continue
                return None

        return None

    def get_videos(self, script_data):
        """
        Downloads TWO videos per scene (A and B).
        Returns a list of tuples: [(path_a, path_b), (path_a, path_b), ...]
        """
        print("🎥 Starting Double-Feature Video Download...")
        video_pairs = []
        placeholder = self._ensure_placeholder_clip()

        for scene in script_data:
            if not isinstance(scene, dict):
                print("   ❌ Skipping invalid scene payload.")
                video_pairs.append((placeholder, placeholder) if placeholder else None)
                continue

            scene_id = scene.get("id", len(video_pairs) + 1)
            queries = self._build_scene_queries(scene)
            if not queries:
                queries = ["abstract"]

            query_a = queries[0]
            query_b = queries[1] if len(queries) > 1 else query_a

            key_a = hashlib.sha256(query_a.casefold().encode("utf-8")).hexdigest()[:12]
            key_b = hashlib.sha256(query_b.casefold().encode("utf-8")).hexdigest()[:12]

            filename_a = f"scene_{scene_id}_{key_a}_a.mp4"
            path_a = self._get_cached_video(filename_a)
            if not path_a:
                path_a = None
                for candidate in queries:
                    url_a = self.search_video(candidate)
                    path_a = self.download_video(url_a, filename_a)
                    if path_a:
                        break

            filename_b = f"scene_{scene_id}_{key_b}_b.mp4"
            path_b = self._get_cached_video(filename_b)
            if not path_b:
                path_b = None
                for candidate in queries[1:] + queries[:1]:
                    url_b = self.search_video(candidate)
                    path_b = self.download_video(url_b, filename_b)
                    if path_b:
                        break

            if not path_a and path_b:
                path_a = path_b
                print(f"      ⚠️ Scene {scene_id} Clip A missing. Using Clip B for both.")
            if not path_b and path_a:
                path_b = path_a
                print(f"      ⚠️ Scene {scene_id} Clip B missing. Using Clip A for both.")

            if not path_a and not path_b and placeholder:
                path_a = placeholder
                path_b = placeholder
                print(f"      ⚠️ Scene {scene_id} using fallback placeholder clip.")
            elif not path_a or not path_b:
                placeholder = self._ensure_placeholder_clip()
                if placeholder:
                    path_a = path_a or placeholder
                    path_b = path_b or placeholder
                    print(f"      ⚠️ Scene {scene_id} patched with fallback placeholder clip.")

            if path_a and path_b:
                video_pairs.append((path_a, path_b))
                print(f"   ✅ Scene {scene_id} Ready (A + B).")
            else:
                fallback = self._ensure_placeholder_clip()
                if fallback:
                    video_pairs.append((fallback, fallback))
                    print(f"   ⚠️ Scene {scene_id} fell back to placeholder clip pair.")
                else:
                    print(f"   ❌ Scene {scene_id} Completely Failed (No videos found).")
                    video_pairs.append(None)

        return video_pairs


# --- TESTING ---
if __name__ == "__main__":
    manager = AssetManager()

    test_script = [
        {
            "id": 1,
            "text": "A sudden twist changes everything.",
            "voiceover": "A sudden twist changes everything.",
            "dialogue": "That changes everything.",
            "captions": "Sudden twist",
            "visual_1": "cyberpunk city neon",
            "visual_2": "hacker typing computer",
            "sound": "glitch hit",
            "edit": "quick whip pan",
            "camera": "dramatic zoom",
            "mood": "turn",
        }
    ]

    results = manager.get_videos(test_script)
    print("🎥 Assets Downloaded:", results)
