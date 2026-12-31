import os
import asyncio
import hashlib
import re
from typing import Optional

import ffmpeg
import edge_tts
from mutagen.mp3 import MP3


class AudioEngine:
    def __init__(self, voice="en-US-AvaNeural"):
        self.voice = voice
        self.output_dir = os.path.join(os.getcwd(), "assets", "audio_clips")
        os.makedirs(self.output_dir, exist_ok=True)
        self._pace_rates = {
            "fast": "+9%",
            "medium": "+4%",
            "slow": "-4%",
        }

    @staticmethod
    def _estimate_duration(text: str) -> float:
        words = max(1, len((text or "").split()))
        return max(3.0, min(18.0, words * 0.34 + 1.2))

    @staticmethod
    def _normalize_tts_text(text: str) -> str:
        clean = " ".join(str(text or "").split())
        if not clean:
            return ""

        # Replace punctuation and separators with clearer pauses for TTS.
        clean = clean.replace("—", ", ").replace("–", ", ").replace("/", " / ")
        clean = re.sub(r"\s*;\s*", ". ", clean)
        clean = re.sub(r"\s*:\s*", ", ", clean)
        clean = re.sub(r"\s*,\s*", ", ", clean)
        clean = re.sub(r"\s*!\s*", "! ", clean)
        clean = re.sub(r"\s*\?\s*", "? ", clean)
        clean = re.sub(r"\s*\.\s*\.\s*\.\s*", "... ", clean)
        clean = re.sub(r"(?<!\.)\.(?!\.)\s*([A-Za-zÀ-ÿ0-9])", r". \1", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean

    @classmethod
    def _compose_spoken_text(cls, scene: dict) -> str:
        parts = []
        voiceover = str(scene.get("voiceover", "")).strip()
        text = str(scene.get("text", "")).strip()
        dialogue = str(scene.get("dialogue", "")).strip()

        main_line = voiceover or text
        if main_line:
            parts.append(main_line)

        if dialogue and dialogue not in main_line:
            parts.append(dialogue)

        composed = " . ".join(part for part in parts if part).strip()
        return cls._normalize_tts_text(composed)

    def _pace_rate(self, scene: dict) -> str:
        pace = str(scene.get("pace", "medium")).strip().lower()
        return self._pace_rates.get(pace, "+4%")

    def _generate_silent_audio(self, text: str, output_filename: str):
        output_path = os.path.join(self.output_dir, output_filename)
        duration = self._estimate_duration(text)

        try:
            source = ffmpeg.input("anullsrc=r=24000:cl=mono", f="lavfi")
            (
                ffmpeg.output(
                    source,
                    output_path,
                    t=duration,
                    acodec="libmp3lame",
                    audio_bitrate="64k",
                )
                .run(overwrite_output=True, quiet=True)
            )
            print(f"      ⚠️ Using silent fallback audio ({duration:.1f}s).")
            return output_path
        except Exception as e:
            print(f"      ❌ Silent fallback audio failed: {e}")
            raise

    def _normalize_audio_file(self, file_path: str) -> str:
        """Normalize loudness so narration is more consistent between scenes."""
        temp_path = f"{file_path}.norm.mp3"
        try:
            source = ffmpeg.input(file_path)
            (
                ffmpeg.output(
                    source.audio.filter("loudnorm", I="-16", LRA="11", TP="-1.5"),
                    temp_path,
                    acodec="libmp3lame",
                    audio_bitrate="96k",
                )
                .run(overwrite_output=True, quiet=True)
            )
            if self.get_audio_duration(temp_path) > 0:
                os.replace(temp_path, file_path)
            else:
                raise ValueError("normalized audio file was empty")
        except Exception as exc:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            print(f"      ⚠️ Audio normalization skipped: {exc}")
        return file_path

    async def generate_audio(self, text, output_filename, rate=None, retries=3):
        output_path = os.path.join(self.output_dir, output_filename)
        temp_output_path = f"{output_path}.part"

        if os.path.exists(temp_output_path):
            try:
                os.remove(temp_output_path)
            except OSError as exc:
                raise RuntimeError(
                    f"Could not remove incomplete TTS temporary file: {temp_output_path}"
                ) from exc

        if os.path.exists(output_path):
            if self.get_audio_duration(output_path) > 0:
                print(f"      ♻️ Reusing cached audio: {output_filename}")
                return output_path
            try:
                os.remove(output_path)
            except OSError:
                pass

        chosen_rate = rate or "+4%"
        spoken_text = self._normalize_tts_text(text)

        for attempt in range(retries):
            try:
                communicate = edge_tts.Communicate(spoken_text, self.voice, rate=chosen_rate)
                try:
                    timeout_seconds = float(os.getenv("TTS_REQUEST_TIMEOUT_SECONDS", "90"))
                    if timeout_seconds <= 0:
                        timeout_seconds = 90.0
                except (TypeError, ValueError):
                    timeout_seconds = 90.0

                try:
                    await asyncio.wait_for(
                        communicate.save(temp_output_path),
                        timeout=timeout_seconds,
                    )
                    if self.get_audio_duration(temp_output_path) > 0:
                        os.replace(temp_output_path, output_path)
                        if self.get_audio_duration(output_path) > 0:
                            return self._normalize_audio_file(output_path)
                    raise ValueError("TTS returned an empty or unreadable audio file")
                finally:
                    if os.path.exists(temp_output_path):
                        try:
                            os.remove(temp_output_path)
                        except OSError:
                            pass

            except Exception as e:
                print(f"      ⚠️ Audio Error (Attempt {attempt+1}/{retries}): {e}")
                if attempt < retries - 1:
                    await asyncio.sleep(2)
                else:
                    print("      ⚠️ Falling back to silent audio.")
                    fallback_path = self._generate_silent_audio(spoken_text, output_filename)
                    if self.get_audio_duration(fallback_path) <= 0:
                        raise RuntimeError("Silent fallback audio failed integrity validation")
                    return fallback_path

    def get_audio_duration(self, file_path):
        try:
            audio = MP3(file_path)
            return audio.info.length
        except Exception as e:
            print(f"❌ Error reading audio length: {e}")
            return 0.0

    async def process_script(self, script_data):
        print(f"🎙️ Starting Audio Generation for {len(script_data)} scenes...")
        narrated = []

        for scene in script_data:
            scene_id = scene['id']
            spoken_text = self._compose_spoken_text(scene) or scene.get('text', '')
            audio_key = hashlib.sha256(
                f"{self.voice}\n{spoken_text}".encode("utf-8")
            ).hexdigest()[:12]
            filename = f"voice_{scene_id}_{audio_key}.mp3"
            rate = self._pace_rate(scene)

            try:
                file_path = await self.generate_audio(spoken_text, filename, rate=rate)
                duration = self.get_audio_duration(file_path)
                if duration <= 0:
                    raise RuntimeError(f"Scene {scene_id} produced invalid audio after fallback")

                scene['audio_path'] = file_path
                scene['duration'] = duration
                narrated.append(scene)

                print(f"   ✅ Scene {scene_id}: {duration:.2f}s generated.")
                await asyncio.sleep(1)

            except Exception as e:
                print(f"   ❌ Scene {scene_id}: no valid audio could be produced ({e}).")
                raise RuntimeError(f"Audio generation failed for scene {scene_id}") from e

        if len(narrated) < len(script_data):
            print(f"   ⚠️ {len(script_data) - len(narrated)} scene(s) dropped without audio.")

        return narrated