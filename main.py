import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from modules.brain import ContentBrain
from modules.asset_manager import AssetManager
from modules.audio import AudioEngine
from modules.composer import Composer

load_dotenv()

CHECKPOINT_DIR = os.path.join(os.getcwd(), "assets", "temp", "checkpoints")
RUN_LOCK_FILE = os.path.join(CHECKPOINT_DIR, ".run.lock")
LOCK_STALE_SECONDS = 6 * 60 * 60


def _ensure_checkpoint_dir() -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def _state_path(signature: str) -> str:
    _ensure_checkpoint_dir()
    return os.path.join(CHECKPOINT_DIR, f"{signature}.json")


def _run_signature(args, run_index: int) -> str:
    topic_part = (args.topic or "AUTO").strip()
    raw = "|".join(
        [
            topic_part,
            getattr(args, "lang", "pt-BR"),
            getattr(args, "voice", "en-US-AvaNeural"),
            getattr(args, "privacy", "private"),
            str(bool(getattr(args, "upload", False))),
            str(bool(getattr(args, "keep_cache", False))),
            str(bool(getattr(args, "fail_fast", False))),
            str(getattr(args, "runs", 1)),
            str(run_index),
            (args.output or "AUTO").strip(),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _read_run_lock() -> Dict[str, Any]:
    if not os.path.exists(RUN_LOCK_FILE):
        return {}
    try:
        with open(RUN_LOCK_FILE, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"pid": int(raw), "created_at": None}
        if isinstance(data, int):
            data = {"pid": data, "created_at": None}
        if not isinstance(data, dict):
            return {}
        pid_value = data.get("pid")
        pid = int(pid_value) if pid_value is not None else None
        created_at = data.get("created_at")
        return {"pid": pid, "created_at": created_at}
    except Exception:
        return {}


def _is_lock_stale(lock_info: Dict[str, Any]) -> bool:
    if not lock_info:
        return True

    pid = lock_info.get("pid")
    if isinstance(pid, int) and pid > 0:
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            # The owning process is definitely gone.
            return True
        except PermissionError:
            # The process exists but cannot be inspected; never steal its lock.
            return False
        except OSError:
            # Unknown OS errors are treated conservatively as a live owner.
            return False
        except Exception:
            return False

    created_at = lock_info.get("created_at")
    if created_at:
        try:
            created = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - created).total_seconds()
            return age >= LOCK_STALE_SECONDS
        except Exception:
            pass

    try:
        age = datetime.now(timezone.utc).timestamp() - os.path.getmtime(RUN_LOCK_FILE)
        return age >= LOCK_STALE_SECONDS
    except Exception:
        return True


def _acquire_run_lock() -> bool:
    _ensure_checkpoint_dir()

    if os.path.exists(RUN_LOCK_FILE):
        lock_info = _read_run_lock()
        if lock_info:
            stale = _is_lock_stale(lock_info)
        else:
            # An empty/malformed file may be a just-created lock whose owner
            # has not written metadata yet. Reclaim only after the stale age.
            try:
                lock_age = datetime.now(timezone.utc).timestamp() - os.path.getmtime(RUN_LOCK_FILE)
                stale = lock_age >= LOCK_STALE_SECONDS
            except OSError:
                return False

        if stale:
            stale_pid = lock_info.get("pid") if lock_info else None
            stale_note = f" from PID {stale_pid}" if stale_pid else ""
            print(f"⚠️ Reclaiming stale run lock{stale_note}.")
            try:
                os.remove(RUN_LOCK_FILE)
            except FileNotFoundError:
                pass
            except Exception as exc:
                print(f"⚠️ Could not remove stale run lock: {exc}")
                return False
        else:
            return False

    try:
        fd = os.open(RUN_LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False

    lock_payload = {
        "pid": os.getpid(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cwd": os.getcwd(),
    }

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(lock_payload, handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        try:
            os.remove(RUN_LOCK_FILE)
        except Exception:
            pass
        print(f"⚠️ Could not persist run lock metadata: {exc}")
        return False

    return True


def _release_run_lock() -> None:
    try:
        if not os.path.exists(RUN_LOCK_FILE):
            return

        # Only remove a lock that is still owned by this process. If another
        # process replaced it, leave that process's lock untouched.
        lock_info = _read_run_lock()
        if lock_info.get("pid") != os.getpid():
            print("⚠️ Run lock ownership changed; leaving the lock untouched.")
            return

        os.remove(RUN_LOCK_FILE)
    except Exception as exc:
        print(f"⚠️ Could not clear run lock: {exc}")


def _prune_checkpoint_files(max_age_days: int = 30, max_files: int = 200) -> None:
    """Prune old checkpoint state only when no active run lock exists."""
    if os.path.exists(RUN_LOCK_FILE) or not os.path.isdir(CHECKPOINT_DIR):
        return

    now = datetime.now(timezone.utc).timestamp()
    cutoff_seconds = max(1, max_age_days) * 24 * 60 * 60
    candidates = []

    try:
        entries = list(os.scandir(CHECKPOINT_DIR))
    except OSError as exc:
        print(f"⚠️ Could not inspect checkpoint directory: {exc}")
        return

    for entry in entries:
        # State files use a 16-character signature followed by .json.
        # Preserve locks, temporary files, and any unrelated files.
        if not entry.is_file(follow_symlinks=False):
            continue
        if not entry.name.endswith(".json") or len(entry.name) != 21:
            continue

        try:
            modified = entry.stat(follow_symlinks=False).st_mtime
        except OSError:
            continue

        if now - modified > cutoff_seconds:
            try:
                os.remove(entry.path)
                print(f"🧹 Removed expired checkpoint: {entry.name}")
            except OSError as exc:
                print(f"⚠️ Could not remove expired checkpoint {entry.name}: {exc}")
        else:
            candidates.append((modified, entry.path, entry.name))

    # Keep the newest checkpoints if a burst of failures exceeded the cap.
    candidates.sort(reverse=True)
    for _, path, filename in candidates[max(0, max_files):]:
        try:
            os.remove(path)
            print(f"🧹 Removed excess checkpoint: {filename}")
        except OSError as exc:
            print(f"⚠️ Could not remove excess checkpoint {filename}: {exc}")


def _is_valid_scene_list(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for scene in value:
        if not isinstance(scene, dict):
            return False
        if not str(scene.get("text", "")).strip():
            return False
    return True


def _has_valid_media_stream(path: Any, stream_type: str) -> bool:
    """Check that a cached media file is readable and contains the expected stream."""
    if not isinstance(path, str) or not os.path.isfile(path):
        return False

    try:
        if os.path.getsize(path) <= 0:
            return False
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_streams",
                "-show_format",
                "-of", "json",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") or []
        has_stream = any(stream.get("codec_type") == stream_type for stream in streams)
        duration = float((payload.get("format") or {}).get("duration") or 0)
        return has_stream and duration > 0
    except (OSError, ValueError, TypeError, subprocess.SubprocessError, json.JSONDecodeError):
        return False


def _is_valid_asset_map(value: Any, scene_count: int) -> bool:
    if not isinstance(value, list) or len(value) != scene_count:
        return False

    for pair in value:
        # None is an intentional signal to render a generated placeholder.
        if pair is None:
            continue
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        if not all(_has_valid_media_stream(path, "video") for path in pair):
            return False

    return True


def _is_valid_rendered_scenes(value: Any, expected_count: int, composer: Composer) -> bool:
    """Reject incomplete, missing, empty, or unreadable cached scene renders."""
    if not isinstance(value, list) or len(value) != expected_count:
        return False

    for path in value:
        if not isinstance(path, str) or not os.path.isfile(path):
            return False
        try:
            if os.path.getsize(path) <= 0 or composer.get_duration(path) <= 0:
                return False
        except OSError:
            return False

    return True


def _is_placeholder_asset(path: Any) -> bool:
    return (
        isinstance(path, str)
        and os.path.basename(path).lower() in {
            "_fallback_placeholder.mp4",
            "_scene_placeholder.mp4",
        }
    )


def _build_asset_quality_report(assets_map: Any, scene_count: int) -> Dict[str, Any]:
    real_scenes = 0
    for pair in assets_map if isinstance(assets_map, list) else []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        if all(
            isinstance(path, str)
            and os.path.isfile(path)
            and os.path.getsize(path) > 0
            and not _is_placeholder_asset(path)
            for path in pair
        ):
            real_scenes += 1

    placeholder_scenes = max(0, scene_count - real_scenes)
    return {
        "status": "passed" if real_scenes > 0 else "blocked_no_real_visuals",
        "scene_count": scene_count,
        "real_visual_scenes": real_scenes,
        "placeholder_scenes": placeholder_scenes,
    }


def _write_quality_report(final_path: str, report: Dict[str, Any]) -> str:
    report_path = f"{final_path}.quality.json"
    temp_path = f"{report_path}.tmp"
    report_data = dict(report)
    report_data["video"] = os.path.basename(final_path)
    report_data["checked_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(report_data, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, report_path)
    return report_path


def _is_valid_final_path(value: Any) -> bool:
    """Require a non-empty, probeable MP4 containing both video and audio."""
    if not isinstance(value, str) or not os.path.isfile(value):
        return False

    try:
        if os.path.getsize(value) <= 0:
            return False
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_streams",
                "-show_format",
                "-of", "json",
                value,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(result.stdout or "{}")
        streams = payload.get("streams") or []
        has_video = any(stream.get("codec_type") == "video" for stream in streams)
        has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
        duration = float((payload.get("format") or {}).get("duration") or 0)
        return has_video and has_audio and duration > 0
    except (OSError, ValueError, TypeError, subprocess.SubprocessError, json.JSONDecodeError):
        return False


def _load_state(signature: str) -> Dict[str, Any]:
    path = _state_path(signature)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {}
        if data.get("signature") and data.get("signature") != signature:
            return {}
        return data
    except Exception:
        return {}


def _save_state(signature: str, state: Dict[str, Any]) -> None:
    path = _state_path(signature)
    temp_path = f"{path}.tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def _clear_state(signature: str) -> None:
    path = _state_path(signature)
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception as exc:
        print(f"⚠️ Could not clear checkpoint state: {exc}")


def clean_cache():
    """
    Safely deletes temporary files.
    Includes a Safety Lock to prevent deleting anything outside the project.
    """
    print("🧹 Cleaning up temporary files...")

    folders_to_clean = [
        os.path.join(os.getcwd(), "assets", "audio_clips"),
        os.path.join(os.getcwd(), "assets", "video_clips"),
        os.path.join(os.getcwd(), "assets", "temp"),
    ]

    for folder in folders_to_clean:
        if not os.path.exists(folder):
            continue

        if "assets" not in folder:
            print(f"   🚨 SECURITY ALERT: Skipping {folder} because it looks unsafe!")
            continue

        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)

            # Checkpoints contain resumable stage state and the active run lock.
            # Never remove this directory during normal cache cleanup.
            if (
                os.path.abspath(folder) == os.path.abspath(os.path.join(os.getcwd(), "assets", "temp"))
                and filename == "checkpoints"
            ):
                print("      Preserving checkpoint directory and active run lock.")
                continue

            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                    print(f"      Deleted: {filename}")
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"   ❌ Failed to delete {file_path}. Reason: {e}")

    print("✨ Workspace clean!")


def preflight(args=None):
    """
    Verifies everything an unattended run depends on. Returns a list of problems;
    an empty list means the pipeline is safe to start.
    """
    problems = []

    if args is not None and args.upload:
        try:
            import modules.publisher  # noqa: F401
        except ImportError as e:
            problems.append(
                f"--upload needs the Google client libraries ({e}). "
                "Run: pip install -r requirements.txt"
            )
        for key in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"):
            if not os.getenv(key):
                problems.append(f"{key} is not set — run authorize_youtube.py once to mint it.")

    if not shutil.which("ffmpeg"):
        problems.append("ffmpeg not found on PATH — install it (see README Prerequisites).")
    if not shutil.which("ffprobe"):
        problems.append("ffprobe not found on PATH — it ships with ffmpeg.")

    if not os.getenv("GEMINI_API_KEY"):
        print("⚠️ GEMINI_API_KEY is missing — fallback scripts will be used.")
    if not os.getenv("PEXELS_API_KEY") and not getattr(args, "upload", False):
        problems.append(
            "PEXELS_API_KEY is required for video generation. Configure it as a repository "
            "Actions secret (or local environment variable); placeholder-only videos are "
            "blocked from publishing."
        )

    avatar = os.path.join(os.getcwd(), "assets", "avatar", "avatars.mp4")
    if not os.path.exists(avatar):
        print(f"⚠️ Avatar clip missing at {avatar} — continuing without avatar injection.")

    return problems


def build_output_name(prefix="short"):
    # Microseconds prevent fast batch runs from overwriting one another.
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.mp4"


def _state_summary_from_script(script_data):
    if not isinstance(script_data, list):
        return 0
    return len(script_data)


async def generate_one(args, run_index: int = 0):
    """
    Runs the full pipeline once. Returns the final video path, or None on failure.
    Uses a checkpoint file so reruns can reuse topic, script, assets, and final render.
    """
    signature = _run_signature(args, run_index)
    state = _load_state(signature)

    lang = getattr(args, "lang", "pt-BR")
    default_voice = "pt-BR-FranciscaNeural" if lang == "pt-BR" else "en-US-AvaNeural"
    voice = args.voice if args.voice != "en-US-AvaNeural" else default_voice

    brain = ContentBrain()
    topic = (state.get("topic") or "").strip() if isinstance(state.get("topic"), str) else None
    if not topic:
        try:
            topic = args.topic or brain.get_trending_topic()
            if args.topic:
                print(f"🎯 Using provided topic: {topic}")
            state["topic"] = topic
            state["signature"] = signature
            state["status"] = "topic_selected"
            _save_state(signature, state)
        except Exception as e:
            print(f"❌ Brain Error: {e}")
            return None

    script = state.get("script")
    if not _is_valid_scene_list(script):
        try:
            script = brain.generate_script(topic, lang=lang)
            if not script:
                print("❌ Script generation failed.")
                return None
            state["script"] = script
            state["scene_count"] = _state_summary_from_script(script)
            state["status"] = "script_generated"
            _save_state(signature, state)
        except Exception as e:
            print(f"❌ Brain Error: {e}")
            return None

    audio_engine = AudioEngine(voice=voice)
    needs_audio = any(
        not isinstance(scene, dict)
        or not _has_valid_media_stream(scene.get("audio_path"), "audio")
        or not isinstance(scene.get("duration"), (int, float))
        or scene.get("duration", 0) <= 0
        for scene in script
    )
    if needs_audio:
        try:
            script = await audio_engine.process_script(script)
            if not script:
                print("❌ No scene produced audio.")
                return None
            state["script"] = script
            state["scene_count"] = _state_summary_from_script(script)
            state["status"] = "audio_generated"
            _save_state(signature, state)
        except Exception as e:
            print(f"❌ Audio Error: {e}")
            return None

    assets_map = state.get("assets_map")
    if not _is_valid_asset_map(assets_map, len(script)):
        try:
            asset_manager = AssetManager()
            assets_map = asset_manager.get_videos(script)
        except Exception as e:
            print(f"❌ Asset Error: {e}")
            print("⚠️ Falling back to placeholder visuals.")
            assets_map = [None] * len(script)

        if not assets_map:
            print("⚠️ No asset map returned. Using placeholder visuals.")
            assets_map = [None] * len(script)
        elif not any(assets_map):
            print("⚠️ No usable stock clips found. Placeholder visuals will be used.")

        state["assets_map"] = assets_map
        state["status"] = "assets_ready"
        _save_state(signature, state)

    composer = Composer()
    final_scene_paths = state.get("final_scene_paths")
    if not _is_valid_rendered_scenes(final_scene_paths, len(script), composer):
        try:
            final_scene_paths = composer.render_all_scenes(script, assets_map)
            if not _is_valid_rendered_scenes(final_scene_paths, len(script), composer):
                raise RuntimeError(
                    f"Rendered scene validation failed: expected {len(script)} valid scenes, "
                    f"received {len(final_scene_paths) if isinstance(final_scene_paths, list) else 0}."
                )
            state["final_scene_paths"] = final_scene_paths
            state["status"] = "scenes_rendered"
            _save_state(signature, state)
        except Exception as e:
            print(f"❌ Composer Error: {e}")
            return None

    if not final_scene_paths:
        print("❌ Failed to generate any scenes.")
        return None

    output_name = state.get("output_name")
    if not output_name:
        output_name = args.output if (args.output and args.runs == 1) else build_output_name()
        state["output_name"] = output_name
        _save_state(signature, state)

    final_path = state.get("final_path")
    if not _is_valid_final_path(final_path):
        try:
            final_path = composer.concatenate_with_transitions(final_scene_paths, output_name)
            if not _is_valid_final_path(final_path):
                raise RuntimeError(
                    "Final render failed ffprobe validation: expected a valid file "
                    "with positive duration and both video and audio streams."
                )
            state["final_path"] = final_path
            state["status"] = "rendered"
            _save_state(signature, state)
        except Exception as e:
            print(f"❌ Stitching Error: {e}")
            return None

    if not final_path:
        print("❌ Final video assembly failed.")
        return None

    quality_report = _build_asset_quality_report(assets_map, len(script))
    state["quality_report"] = quality_report
    _write_quality_report(final_path, quality_report)
    _save_state(signature, state)

    if quality_report["status"] == "blocked_no_real_visuals":
        print("❌ Quality gate blocked this video: no real stock-visual scenes were available.")
        state["status"] = "quality_blocked"
        _save_state(signature, state)
        if args.upload:
            return None

    if args.upload:
        if not _is_valid_final_path(final_path):
            print("❌ Upload skipped: rendered video is missing or empty.")
            state["status"] = "upload_skipped_invalid_output"
            _save_state(signature, state)
            return None

        metadata = brain.generate_metadata(topic, script)
        already_uploaded = bool(state.get("uploaded")) and os.path.exists(final_path)
        if not already_uploaded:
            try:
                from modules.publisher import YouTubeUploader

                upload_url = YouTubeUploader().upload(
                    final_path,
                    title=metadata["title"],
                    description=metadata["description"],
                    tags=metadata["tags"],
                    privacy_status=args.privacy,
                )
                state["uploaded"] = True
                state["upload_url"] = upload_url
                state["status"] = "uploaded"
                _save_state(signature, state)
            except Exception as e:
                state["status"] = "upload_failed"
                _save_state(signature, state)
                print(f"❌ Upload Error: {e}")
                return None

    if final_path and not args.keep_cache and (not args.upload or state.get("uploaded")):
        clean_cache()
        _clear_state(signature)
    elif final_path:
        state["status"] = "complete" if not args.upload else state.get("status", "pending_upload")
        _save_state(signature, state)

    return final_path


async def main_async(args):
    if args.check:
        problems = preflight(args)
        for problem in problems:
            print(f"❌ {problem}")
        if problems:
            return 1
        print("✅ Preflight passed — ready to run.")
        return 0

    if not _acquire_run_lock():
        print("❌ Another run is already in progress. Remove the stale lock in assets/temp/checkpoints/.run.lock if needed.")
        return 1

    try:
        problems = preflight(args)
        if problems:
            for problem in problems:
                print(f"❌ {problem}")
            return 1

        produced = []
        for run_index in range(args.runs):
            if args.runs > 1:
                print(f"\n===== RUN {run_index + 1}/{args.runs} =====")
            print("🚀 STARTING AUTOMATION...")

            try:
                final_path = await generate_one(args, run_index=run_index)
            except Exception as e:
                print(f"❌ Unexpected failure: {e}")
                final_path = None

            if final_path:
                produced.append(final_path)
            elif args.fail_fast:
                print("🛑 Stopping: --fail-fast is set.")
                break

        print(f"\n📦 Produced {len(produced)}/{args.runs} video(s).")
        for path in produced:
            print(f"   • {path}")

        return 0 if len(produced) == args.runs else 1
    finally:
        _release_run_lock()
        if not os.path.exists(RUN_LOCK_FILE):
            _prune_checkpoint_files()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="AutoShorts AI — generate faceless YouTube Shorts end-to-end."
    )
    parser.add_argument("--topic", help="Skip the AI topic picker and use this topic.")
    parser.add_argument("--runs", type=int, default=1, help="How many videos to generate (default: 1).")
    parser.add_argument("--lang", choices=["pt-BR", "en"], default="pt-BR", help="Language for voiceover and script (default: pt-BR).")
    parser.add_argument("--voice", default="en-US-AvaNeural", help="edge-tts voice.")
    parser.add_argument("--output", help="Output filename for a single run (default: timestamped).")
    parser.add_argument("--keep-cache", action="store_true", help="Keep intermediate audio/video files.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop the batch on the first failed run.")
    parser.add_argument("--check", action="store_true", help="Run preflight checks and exit.")
    parser.add_argument("--upload", action="store_true", help="Upload each finished video to YouTube.")
    parser.add_argument(
        "--privacy",
        choices=("private", "unlisted", "public"),
        default="private",
        help="Privacy status for uploads (default: private).",
    )

    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


if __name__ == "__main__":
    sys.exit(asyncio.run(main_async(parse_args())))