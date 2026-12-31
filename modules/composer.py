import os
import random
import hashlib
import textwrap
from typing import Any, Optional

import ffmpeg


class Composer:
    """
    Scene renderer and final video compositor.

    Upgrades over the previous version:
    - subtle motion inside every scene so clips feel animated instead of static
    - cleaner subtitle styling and safer wrapping
    - smoother fades at scene level and in the final stitch
    - more consistent vertical-crop handling for shorts output
    """

    def __init__(self):
        self.temp_dir = os.path.join(os.getcwd(), "assets", "temp")
        self.final_dir = os.path.join(os.getcwd(), "assets", "final")
        self.avatar_path = os.path.join(os.getcwd(), "assets", "avatar", "avatars.mp4")
        self.placeholder_path = os.path.join(self.temp_dir, "_scene_placeholder.mp4")

        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(self.final_dir, exist_ok=True)

        # Safe xfade options that keep the edit energetic without being distracting.
        self.transitions = [
            "fade",
            "fadeblack",
            "wipeleft",
            "wiperight",
            "slideleft",
            "slideright",
            "smoothleft",
            "smoothright",
        ]

        self.target_width = 1080
        self.target_height = 1920
        self.fps = 30
        self.scene_fade_in = 0.12
        self.scene_fade_out = 0.18
        self.transition_duration = 0.45
        self.max_zoom = 1.10

    def _is_usable_video_file(self, path: Any) -> bool:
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

    def _ensure_placeholder_clip(self, duration: float = 8.0) -> Optional[str]:
        """Create a reusable fallback clip if no usable stock clip exists."""
        if os.path.exists(self.placeholder_path):
            if self._is_usable_video_file(self.placeholder_path):
                return self.placeholder_path
            try:
                os.remove(self.placeholder_path)
            except OSError:
                pass

        try:
            source = ffmpeg.input(
                f"color=c=black:s={self.target_width}x{self.target_height}:r={self.fps}:d={max(1.0, float(duration)):.1f}",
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
                return None
            return self.placeholder_path
        except Exception as exc:
            print(f"⚠️ Could not create placeholder clip: {exc}")
            return None

    def get_duration(self, filepath: str) -> float:
        try:
            probe = ffmpeg.probe(filepath)
            return float(probe["format"]["duration"])
        except Exception:
            return 0.0

    @staticmethod
    def _scene_caption_text(scene: dict) -> str:
        caption = str(scene.get("captions", "")).strip() or str(scene.get("caption", "")).strip()
        if caption:
            return caption
        voiceover = str(scene.get("voiceover", "")).strip() or str(scene.get("text", "")).strip()
        return voiceover[:96]

    @staticmethod
    def _escape_ass_text(text: str) -> str:
        clean = " ".join(str(text or "").split())
        return (
            clean.replace("\\", "\\\\")
            .replace("{", "\\{")
            .replace("}", "\\}")
            .replace(",", "，")
        )

    @staticmethod
    def _wrap_caption(text: str, width: int = 24, max_lines: int = 2) -> str:
        clean = " ".join(str(text or "").split())
        if not clean:
            return ""
        lines = textwrap.wrap(clean, width=width)
        if not lines:
            return clean
        return "\\N".join(lines[:max_lines])

    def _write_scene_subtitle(self, scene_id: int, duration: float, caption: str) -> Optional[str]:
        caption = self._wrap_caption(self._escape_ass_text(caption))
        if not caption:
            return None

        subtitle_path = os.path.join(self.temp_dir, f"scene_{scene_id}_caption.ass")
        end_seconds = max(0.5, float(duration) - 0.12)

        ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {self.target_width}
PlayResY: {self.target_height}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H7F000000,1,0,0,0,100,100,0,0,1,8,2,2,72,72,212,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:{end_seconds:05.2f},Default,,0,0,0,,{caption}
"""
        with open(subtitle_path, "w", encoding="utf-8") as handle:
            handle.write(ass)
        return subtitle_path

    def _pace_split(self, total_duration: float, pace: str):
        pace = str(pace or "medium").strip().lower()
        if pace == "fast":
            return total_duration * 0.42, total_duration * 0.58
        if pace == "slow":
            return total_duration * 0.60, total_duration * 0.40
        return total_duration * 0.50, total_duration * 0.50

    def _motion_crop(self, stream, duration: float, scene_id: int, variant: int = 0, avatar: bool = False):
        """
        Add subtle animated movement so the edit feels alive even when source clips are static.
        """
        duration = max(0.5, float(duration))
        phase = (scene_id * 0.83) + (variant * 1.37)
        speed = 0.55 if avatar else 0.35
        x_amp = 0.05 if avatar else 0.08
        y_amp = 0.04 if avatar else 0.06

        x_expr = f"(in_w-out_w)/2 + ((in_w-out_w)*{x_amp})*sin(t*{speed}+{phase:.4f})"
        y_expr = f"(in_h-out_h)/2 + ((in_h-out_h)*{y_amp})*cos(t*{speed*0.85:.4f}+{phase:.4f})"

        # We intentionally scale a little larger than the target frame so the crop has room to move.
        return (
            stream
            .filter("scale", 1200, 2133, force_original_aspect_ratio="increase")
            .filter("crop", self.target_width, self.target_height, x_expr, y_expr)
            .filter("fps", fps=self.fps, round="up")
        )

    def _apply_scene_finish(self, stream, duration: float):
        duration = max(0.5, float(duration))
        fade_in = min(self.scene_fade_in, max(0.05, duration * 0.15))
        fade_out = min(self.scene_fade_out, max(0.08, duration * 0.20))
        fade_out_start = max(0.0, duration - fade_out)
        return (
            stream
            .filter("fade", type="in", start_time=0, duration=fade_in)
            .filter("fade", type="out", start_time=fade_out_start, duration=fade_out)
        )

    def _build_audio_stream(self, audio_path: str, duration: float):
        duration = max(0.5, float(duration))
        fade_in = min(0.08, duration * 0.12)
        fade_out = min(0.16, duration * 0.18)
        fade_out_start = max(0.0, duration - fade_out)
        return (
            ffmpeg.input(audio_path)
            .filter("afade", t="in", st=0, d=fade_in)
            .filter("afade", t="out", st=fade_out_start, d=fade_out)
        )

    def _build_video_stream(self, video_path: str, duration: float, scene_id: int, variant: int = 0, avatar: bool = False):
        source = (
            ffmpeg.input(video_path, stream_loop=-1)
            .trim(duration=max(0.5, float(duration) + 0.25))
            .setpts("PTS-STARTPTS")
        )

        if avatar:
            # Keep the talking-head crop tighter and more centered.
            source = (
                source
                .filter("crop", "iw", "ih-150", 0, 0)
            )

        source = self._motion_crop(source, duration, scene_id=scene_id, variant=variant, avatar=avatar)
        return self._apply_scene_finish(source, duration)

    def process_scene(self, scene, video_pair, is_avatar=False):
        """
        Combines audio with visuals and returns a fully rendered scene file.
        """
        scene_id = scene["id"]
        audio_path = scene["audio_path"]
        total_duration = float(scene["duration"])
        pace = scene.get("pace", "medium")

        source_paths = video_pair if isinstance(video_pair, (list, tuple)) else (video_pair,)
        render_signature = [
            str(scene_id),
            str(scene.get("text", "")),
            str(scene.get("voiceover", "")),
            str(scene.get("captions", "")),
            str(audio_path or ""),
            "avatar" if is_avatar else "stock",
        ]
        render_signature.extend(
            os.path.abspath(os.fspath(path)) if isinstance(path, (str, os.PathLike)) else str(path)
            for path in source_paths
        )
        render_key = hashlib.sha256("\n".join(render_signature).encode("utf-8")).hexdigest()[:12]
        output_path = os.path.join(self.temp_dir, f"scene_{scene_id}_{render_key}.mp4")

        try:
            audio_stream = self._build_audio_stream(audio_path, total_duration)

            if is_avatar:
                print(f"   ⚙️ Processing Scene {scene_id}: 🤖 Avatar Mode (animated crop)")
                video_stream = self._build_video_stream(
                    video_pair[0],
                    total_duration + 0.35,
                    scene_id=scene_id,
                    variant=0,
                    avatar=True,
                )
            else:
                print(f"   ⚙️ Processing Scene {scene_id}: 🎞️ A/B Split Mode")
                path_a, path_b = video_pair

                duration_a, duration_b = self._pace_split(total_duration, pace)
                duration_b = max(0.5, duration_b + 0.35)

                stream_a = self._build_video_stream(path_a, duration_a, scene_id=scene_id, variant=0, avatar=False)
                stream_b = self._build_video_stream(path_b, duration_b, scene_id=scene_id, variant=1, avatar=False)
                video_stream = ffmpeg.concat(stream_a, stream_b, v=1, a=0)

            caption_text = self._scene_caption_text(scene)
            subtitle_path = self._write_scene_subtitle(scene_id, total_duration, caption_text)
            if subtitle_path:
                video_stream = ffmpeg.filter(video_stream, "subtitles", subtitle_path)

            runner = ffmpeg.output(
                video_stream,
                audio_stream,
                output_path,
                vcodec="libx264",
                acodec="aac",
                pix_fmt="yuv420p",
                preset="slow",
                crf=18,
                movflags="faststart",
                shortest=None,
            )

            runner.run(overwrite_output=True, quiet=True)

            if not self._is_usable_video_file(output_path):
                raise ValueError("Rendered scene did not produce a valid video file")

            return output_path

        except ffmpeg.Error as e:
            error_text = e.stderr.decode("utf8", errors="replace") if e.stderr else str(e)
            print(f"❌ Render Fail Scene {scene_id}: {error_text}")
            return None
        except Exception as exc:
            print(f"❌ Render Fail Scene {scene_id}: {exc}")
            return None

    def render_all_scenes(self, script_data, video_pairs):
        """
        Iterates the script, injects avatar scenes when available, and renders individual scenes.
        """
        rendered_paths = []

        avatar_indices = []
        if len(script_data) >= 4 and os.path.exists(self.avatar_path):
            valid_range = list(range(1, len(script_data) - 1))
            count_to_pick = 2 if len(valid_range) >= 2 else 1
            avatar_indices = random.sample(valid_range, count_to_pick)
            avatar_indices.sort()
            human_readable_indices = [i + 1 for i in avatar_indices]
            print(f"🎲 Avatar set for Scenes: {human_readable_indices}")

        for i, scene in enumerate(script_data):
            current_pair = video_pairs[i] if i < len(video_pairs) else None
            is_avatar = False

            if i in avatar_indices:
                current_pair = (self.avatar_path, None)
                is_avatar = True
            elif current_pair is None:
                placeholder = self._ensure_placeholder_clip(scene.get("duration", 8.0))
                if placeholder:
                    current_pair = (placeholder, placeholder)
                    print(f"   ⚠️ Scene {scene.get('id', i + 1)} missing stock clips. Using placeholder fallback.")
                else:
                    continue

            output_path = self.process_scene(scene, current_pair, is_avatar)
            if output_path:
                rendered_paths.append(output_path)

        return rendered_paths

    def concatenate_with_transitions(self, video_paths, output_filename="final_short.mp4"):
        """
        Stitch rendered scenes together with smoother transitions and high-quality encoding.
        """
        print("🎬 Stitching final video...")
        output_path = os.path.join(self.final_dir, output_filename)

        if os.path.exists(output_path):
            try:
                os.remove(output_path)
            except Exception:
                print("⚠️ Warning: Could not delete old file. It might be open in a player.")

        if not video_paths:
            return None

        input1 = ffmpeg.input(video_paths[0])
        v_stream = input1.video
        a_stream = input1.audio

        current_dur = self.get_duration(video_paths[0])

        for i in range(1, len(video_paths)):
            next_clip = ffmpeg.input(video_paths[i])
            next_dur = self.get_duration(video_paths[i])

            trans_dur = min(self.transition_duration, current_dur * 0.25, next_dur * 0.25)
            trans_dur = max(0.20, trans_dur)
            offset = max(0.0, current_dur - trans_dur)

            effect = random.choice(self.transitions)
            print(f"   ✨ Transition {i}: '{effect}' at {offset:.2f}s")

            v_stream = ffmpeg.filter(
                [v_stream, next_clip.video],
                "xfade",
                transition=effect,
                duration=trans_dur,
                offset=offset,
            )

            a_stream = ffmpeg.filter(
                [a_stream, next_clip.audio],
                "acrossfade",
                d=trans_dur,
            )

            current_dur = (current_dur + next_dur) - trans_dur

        try:
            runner = ffmpeg.output(
                v_stream,
                a_stream,
                output_path,
                vcodec="libx264",
                acodec="aac",
                pix_fmt="yuv420p",
                movflags="faststart",
                preset="slow",
                crf=18,
            )

            runner.run(overwrite_output=True, quiet=False)

            if not self._is_usable_video_file(output_path):
                raise ValueError("Final stitched video failed validation")

            print(f"✅ FINAL VIDEO SAVED: {output_path}")
            return output_path

        except ffmpeg.Error as e:
            error_log = e.stderr.decode("utf8", errors="replace") if e.stderr else str(e)
            print(f"❌ Stitching Error: {error_log}")
            return None
        except Exception as exc:
            print(f"❌ Stitching Error: {exc}")
            return None
