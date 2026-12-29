import os
import asyncio
import hashlib
import ffmpeg
import edge_tts
from mutagen.mp3 import MP3


class AudioEngine:
    def __init__(self, voice="en-US-AvaNeural"):
        self.voice = voice
        self.output_dir = os.path.join(os.getcwd(), "assets", "audio_clips")
        os.makedirs(self.output_dir, exist_ok=True)

    @staticmethod
    def _estimate_duration(text: str) -> float:
        words = max(1, len((text or "").split()))
        # Rough fallback for Portuguese/English narration pacing.
        return max(3.0, min(18.0, words * 0.34 + 1.2))

    def _generate_silent_audio(self, text: str, output_filename: str):
        """
        Creates a silent MP3 fallback if TTS is unavailable.
        This keeps the pipeline moving even when voice generation fails.
        """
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

    async def generate_audio(self, text, output_filename, retries=3):
        """
        Generates MP3 with retry logic to handle connection drops.
        """
        output_path = os.path.join(self.output_dir, output_filename)
        temp_output_path = f"{output_path}.part"

        # A .part file may remain if a previous process was killed mid-synthesis.
        if os.path.exists(temp_output_path):
            try:
                os.remove(temp_output_path)
            except OSError as exc:
                raise RuntimeError(
                    f"Could not remove incomplete TTS temporary file: {temp_output_path}"
                ) from exc

        # The filename is content-addressed by voice and narration; reuse only
        # a previously generated file that still parses as valid MP3 audio.
        if os.path.exists(output_path):
            if self.get_audio_duration(output_path) > 0:
                print(f"      ♻️ Reusing cached audio: {output_filename}")
                return output_path
            try:
                os.remove(output_path)
            except OSError:
                pass

        for attempt in range(retries):
            try:
                # Rate +10% for engagement
                communicate = edge_tts.Communicate(text, self.voice, rate="+10%")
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
                            return output_path
                    raise ValueError("TTS returned an empty or unreadable audio file")
                finally:
                    # Never leave a partial temporary render to be mistaken for
                    # a reusable cache entry on the next attempt or process run.
                    if os.path.exists(temp_output_path):
                        try:
                            os.remove(temp_output_path)
                        except OSError:
                            pass

            except Exception as e:
                print(f"      ⚠️ Audio Error (Attempt {attempt+1}/{retries}): {e}")
                if attempt < retries - 1:
                    await asyncio.sleep(2)  # Wait 2 seconds before retrying
                else:
                    print("      ⚠️ Falling back to silent audio.")
                    fallback_path = self._generate_silent_audio(text, output_filename)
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

        # Every scene should survive audio failures so the automation can still render.
        narrated = []

        for scene in script_data:
            scene_id = scene['id']
            text = scene['text']
            audio_key = hashlib.sha256(
                f"{self.voice}\n{text}".encode("utf-8")
            ).hexdigest()[:12]
            filename = f"voice_{scene_id}_{audio_key}.mp3"

            try:
                # Generate Audio
                file_path = await self.generate_audio(text, filename)

                # Get Duration
                duration = self.get_audio_duration(file_path)
                if duration <= 0:
                    raise RuntimeError(f"Scene {scene_id} produced invalid audio after fallback")

                # Update Scene Data
                scene['audio_path'] = file_path
                scene['duration'] = duration
                narrated.append(scene)

                print(f"   ✅ Scene {scene_id}: {duration:.2f}s generated.")

                # CRITICAL: Sleep for 1 second to be polite to the API
                # This prevents the "Connection Timeout" error
                await asyncio.sleep(1)

            except Exception as e:
                print(f"   ❌ Scene {scene_id}: no valid audio could be produced ({e}).")
                raise RuntimeError(f"Audio generation failed for scene {scene_id}") from e

        if len(narrated) < len(script_data):
            print(f"   ⚠️ {len(script_data) - len(narrated)} scene(s) dropped without audio.")

        return narrated