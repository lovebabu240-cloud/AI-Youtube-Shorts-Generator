import os
import random
import hashlib
import textwrap
import ffmpeg


class Composer:
    def __init__(self):
        self.temp_dir = os.path.join(os.getcwd(), "assets", "temp")
        self.final_dir = os.path.join(os.getcwd(), "assets", "final")
        self.avatar_path = os.path.join(os.getcwd(), "assets", "avatar", "avatars.mp4")
        self.placeholder_path = os.path.join(self.temp_dir, "_scene_placeholder.mp4")

        os.makedirs(self.temp_dir, exist_ok=True)
        os.makedirs(self.final_dir, exist_ok=True)
        self.transitions = ["fade", "diagbr", "diagtl"]

    def _is_usable_video_file(self, path):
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

    def _ensure_placeholder_clip(self, duration: float = 8.0):
        """Create a reusable black fallback clip if stock footage is unavailable."""
        if os.path.exists(self.placeholder_path):
            if self._is_usable_video_file(self.placeholder_path):
                return self.placeholder_path
            print("⚠️ Cached scene placeholder is invalid. Regenerating.")
            try:
                os.remove(self.placeholder_path)
            except OSError as exc:
                print(f"⚠️ Could not remove invalid scene placeholder: {exc}")
                return None

        try:
            source = ffmpeg.input(
                f"color=c=black:s=1080x1920:r=30:d={max(1.0, float(duration)):.1f}",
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
                raise ValueError("Generated scene placeholder failed video validation")
            return self.placeholder_path
        except Exception as e:
            print(f"⚠️ Could not create placeholder clip: {e}")
            return None

    def get_duration(self, filepath):
        try:
            probe = ffmpeg.probe(filepath)
            return float(probe["format"]["duration"])
        except Exception:
            return 0.0

    @staticmethod
    def _scene_caption_text(scene):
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
    def _wrap_caption(text: str, width: int = 28, max_lines: int = 2) -> str:
        clean = " ".join(str(text or "").split())
        if not clean:
            return ""
        lines = textwrap.wrap(clean, width=width)
        if not lines:
            return clean
        return "\\N".join(lines[:max_lines])

    def _write_scene_subtitle(self, scene_id: int, duration: float, caption: str) -> str | None:
        caption = self._wrap_caption(self._escape_ass_text(caption))
        if not caption:
            return None

        subtitle_path = os.path.join(self.temp_dir, f"scene_{scene_id}_caption.ass")
        end_seconds = max(0.5, float(duration) - 0.15)
        ass = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,58,&H00FFFFFF,&H00FFFFFF,&H00000000,&H7F000000,1,0,0,0,100,100,0,0,1,6,1,2,80,80,205,1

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
            return total_duration * 0.38, total_duration * 0.62
        if pace == "slow":
            return total_duration * 0.58, total_duration * 0.42
        return total_duration * 0.50, total_duration * 0.50

    def process_scene(self, scene, video_pair, is_avatar=False):
        """
        Combines Audio with Visuals.
        - If Avatar: Loop single video + CROP LOGO.
        - If Stock: Split duration with pace-aware emphasis.
        """
        scene_id = scene["id"]
        audio_path = scene["audio_path"]
        total_duration = scene["duration"]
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
            input_audio = ffmpeg.input(audio_path)

            if is_avatar:
                print(f"   ⚙️ Processing Scene {scene_id}: 🤖 Avatar Mode (Cropped)")

                video_stream = (
                    ffmpeg.input(video_pair[0], stream_loop=-1)
                    .trim(duration=total_duration + 0.5)
                    .setpts("PTS-STARTPTS")
                    .filter("crop", "iw", "ih-150", 0, 0)
                    .filter("scale", 1080, 1920, force_original_aspect_ratio="increase")
                    .filter("crop", 1080, 1920)
                    .filter("fps", fps=30, round="up")
                )
            else:
                print(f"   ⚙️ Processing Scene {scene_id}: 🎞️ A/B Split Mode")
                path_a, path_b = video_pair

                duration_a, duration_b = self._pace_split(total_duration, pace)
                duration_b += 0.5

                stream_a = (
                    ffmpeg.input(path_a, stream_loop=-1)
                    .trim(duration=duration_a)
                    .setpts("PTS-STARTPTS")
                    .filter("scale", 1080, 1920, force_original_aspect_ratio="increase")
                    .filter("crop", 1080, 1920)
                    .filter("fps", fps=30, round="up")
                )

                stream_b = (
                    ffmpeg.input(path_b, stream_loop=-1)
                    .trim(duration=duration_b)
                    .setpts("PTS-STARTPTS")
                    .filter("scale", 1080, 1920, force_original_aspect_ratio="increase")
                    .filter("crop", 1080, 1920)
                    .filter("fps", fps=30, round="up")
                )

                video_stream = ffmpeg.concat(stream_a, stream_b, v=1, a=0)

            caption_text = self._scene_caption_text(scene)
            subtitle_path = self._write_scene_subtitle(scene_id, total_duration, caption_text)
            if subtitle_path:
                video_stream = ffmpeg.filter(video_stream, "subtitles", subtitle_path)

            runner = ffmpeg.output(
                video_stream,
                input_audio,
                output_path,
                vcodec="libx264",
                acodec="aac",
                pix_fmt="yuv420p",
                shortest=None,
            )

            runner.run(overwrite_output=True, quiet=True)
            return output_path

        except ffmpeg.Error as e:
            print(f"❌ Render Fail Scene {scene_id}: {e.stderr.decode('utf8') if e.stderr else str(e)}")
            return None

    def render_all_scenes(self, script_data, video_pairs):
        """
        Iterates script, handles Avatar injection logic (TWICE), and renders individual scenes.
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
        Stitches rendered scenes together.
        INCLUDES FIXES FOR: Windows 0x80004005 Error & Playback Issues.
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

            trans_dur = 0.5
            offset = current_dur - trans_dur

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
                preset="medium",
            )

            runner.run(overwrite_output=True, quiet=False)

            print(f"✅ FINAL VIDEO SAVED: {output_path}")
            return output_path

        except ffmpeg.Error as e:
            error_log = e.stderr.decode("utf8") if e.stderr else str(e)
            print(f"❌ Stitching Error: {error_log}")
            return None
