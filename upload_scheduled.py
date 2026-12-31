#!/usr/bin/env python3
"""
AutoShorts AI — Upload agendado.
Publica vídeos pendentes sem ultrapassar o ciclo de automação.

Uso:
    python upload_scheduled.py              # Envia os vídeos pendentes respeitando o orçamento atual
    python upload_scheduled.py --setup-cron  # Configura o cron automático
    python upload_scheduled.py --status      # Mostra o progresso
"""

import os
import sys
import json
import time
import argparse
import subprocess
from datetime import datetime
from typing import Any, Dict, List

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from modules.uploader import authenticate, upload_video, UploadOutcomeUncertain, _validate_video_file
from modules.metadata_generator import generate_metadata_batch, load_metadata
from modules.automation_budget import AutomationState

VIDEO_DIR = os.path.join(PROJECT_DIR, "assets", "final")
HISTORY_FILE = os.path.join(VIDEO_DIR, "upload_history.json")
UNCERTAIN_FILE = os.path.join(VIDEO_DIR, "upload_uncertain.json")
METADATA_FILE = os.path.join(VIDEO_DIR, "metadata_review.json")
REPORT_FILE = os.path.join(VIDEO_DIR, "automation_run_report.json")
UPLOAD_LOCK_FILE = os.path.join(VIDEO_DIR, ".upload.lock")
UPLOAD_LOCK_STALE_SECONDS = 6 * 60 * 60
SCHEDULE_LOG = os.path.join(PROJECT_DIR, "upload_schedule.log")
DEFAULT_VIDEOS_PER_DAY = 1
DELAY_BETWEEN_UPLOADS = 45  # Small buffer for manual batches; daily automation usually uploads one video.


def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(SCHEDULE_LOG, 'a', encoding='utf-8') as f:
        f.write(line + "\n")


def _atomic_write_json(path: str, data: Any) -> None:
    parent_dir = os.path.dirname(path) or "."
    os.makedirs(parent_dir, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=4)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)

    # Persist the directory entry where supported (POSIX); Windows may not
    # expose O_DIRECTORY, so the atomic replace remains the portable fallback.
    if hasattr(os, "O_DIRECTORY"):
        try:
            dir_fd = os.open(parent_dir, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Upload history is unreadable ({HISTORY_FILE}); refusing uploads to prevent duplicates."
        ) from exc

    if not isinstance(data, list):
        raise RuntimeError(
            f"Upload history has an invalid format ({HISTORY_FILE}); refusing uploads to prevent duplicates."
        )

    for index, entry in enumerate(data):
        if isinstance(entry, str) and entry.strip():
            continue
        if isinstance(entry, dict) and isinstance(entry.get("filename"), str) and entry["filename"].strip():
            continue
        raise RuntimeError(
            f"Upload history entry {index} is invalid ({HISTORY_FILE}); refusing uploads to prevent duplicates."
        )

    return data


def save_history(history):
    _atomic_write_json(HISTORY_FILE, history)


def load_run_report():
    if not os.path.exists(REPORT_FILE):
        return {}
    try:
        with open(REPORT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, IOError):
        return {}


def save_run_report(report: Dict[str, Any]) -> None:
    _atomic_write_json(REPORT_FILE, report)


def load_uncertain_uploads():
    if not os.path.exists(UNCERTAIN_FILE):
        return []

    try:
        with open(UNCERTAIN_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        raise RuntimeError(
            f"Uncertain-upload ledger is unreadable ({UNCERTAIN_FILE}); refusing automatic retries."
        ) from exc

    if not isinstance(data, list):
        raise RuntimeError(
            f"Uncertain-upload ledger has an invalid format ({UNCERTAIN_FILE}); refusing automatic retries."
        )
    for index, entry in enumerate(data):
        if not isinstance(entry, dict) or not isinstance(entry.get("filename"), str) or not entry["filename"].strip():
            raise RuntimeError(
                f"Uncertain-upload entry {index} is invalid ({UNCERTAIN_FILE}); refusing automatic retries."
            )
    return data


def save_uncertain_uploads(entries):
    _atomic_write_json(UNCERTAIN_FILE, entries)


def _set_upload_attempt(filename: str, status: str, reason: str = "") -> None:
    entries = load_uncertain_uploads()
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = next((item for item in entries if item.get("filename") == filename), None)
    if entry is None:
        entry = {"filename": filename}
        entries.append(entry)
    entry.update({
        "status": status,
        "reason": reason,
        "updated_at": now,
    })
    if status == "in_progress":
        entry["started_at"] = now
    save_uncertain_uploads(entries)


def _remove_upload_attempt(filename: str) -> None:
    entries = load_uncertain_uploads()
    remaining = [item for item in entries if item.get("filename") != filename]
    if len(remaining) != len(entries):
        save_uncertain_uploads(remaining)


def _persist_upload_reservation() -> None:
    """Push the in-progress ledger to the repo before contacting YouTube in CI."""
    if os.getenv("GITHUB_ACTIONS", "").lower() != "true":
        return

    branch = os.getenv("GITHUB_REF_NAME") or "Main"
    relative_path = os.path.relpath(UNCERTAIN_FILE, PROJECT_DIR)
    git_env = os.environ.copy()
    git_env.setdefault("GIT_TERMINAL_PROMPT", "0")

    subprocess.run(
        ["git", "add", "-f", "--", relative_path],
        cwd=PROJECT_DIR,
        env=git_env,
        check=True,
        capture_output=True,
        text=True,
    )
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", relative_path],
        cwd=PROJECT_DIR,
        env=git_env,
        capture_output=True,
        text=True,
    )
    if staged.returncode == 0:
        return
    if staged.returncode != 1:
        raise RuntimeError(f"Could not inspect staged upload reservation: {staged.stderr}")

    subprocess.run(
        [
            "git",
            "-c", "user.name=github-actions[bot]",
            "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-m",
            f"[skip ci] Reserve upload attempt on {os.path.basename(relative_path)}",
            "--", relative_path,
        ],
        cwd=PROJECT_DIR,
        env=git_env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "push", "origin", f"HEAD:{branch}"],
        cwd=PROJECT_DIR,
        env=git_env,
        check=True,
        capture_output=True,
        text=True,
    )


def get_pending_videos():
    if not os.path.exists(VIDEO_DIR):
        return []

    all_videos = sorted([f for f in os.listdir(VIDEO_DIR) if f.lower().endswith('.mp4')])
    history = load_history()
    uploaded = [
        entry.get('filename', entry) if isinstance(entry, dict) else entry
        for entry in history
    ]
    uncertain_entries = load_uncertain_uploads()
    # If history already confirms an upload, clear any leftover in-progress marker
    # (for example, if the process crashed after history save but before cleanup).
    stale_markers = [
        entry["filename"] for entry in uncertain_entries
        if entry["filename"] in uploaded
    ]
    for filename in stale_markers:
        _remove_upload_attempt(filename)
    uncertain_names = {
        entry["filename"] for entry in uncertain_entries
        if entry["filename"] not in uploaded
    }
    pending = []
    for video in all_videos:
        if video in uploaded or video in uncertain_names:
            continue

        quality_path = os.path.join(VIDEO_DIR, f"{video}.quality.json")
        quality = {}
        if os.path.exists(quality_path):
            try:
                with open(quality_path, "r", encoding="utf-8") as handle:
                    quality = json.load(handle)
            except Exception as exc:
                raise RuntimeError(
                    f"Quality report is unreadable for {video}; refusing to publish."
                ) from exc

            if not isinstance(quality, dict) or not isinstance(quality.get("status"), str):
                raise RuntimeError(
                    f"Quality report is invalid for {video}; refusing to publish."
                )

        quality_status = quality.get("status", "")
        if quality_status == "blocked_no_real_visuals":
            log(f"⏭️ Skipping {video}: quality gate reports no real visual assets.")
            continue
        if str(quality_status).startswith("blocked_") and quality_status != "blocked_invalid_media":
            log(f"⏭️ Skipping {video}: quality gate status is {quality_status}.")
            continue

        try:
            _validate_video_file(os.path.join(VIDEO_DIR, video))
        except Exception as exc:
            quality.update({
                "status": "blocked_invalid_media",
                "video": video,
                "reason": str(exc)[:500],
                "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            })
            _atomic_write_json(quality_path, quality)
            log(f"⏭️ Skipping {video}: invalid or unreadable MP4 ({exc}).")
            continue

        if quality_status == "blocked_invalid_media":
            # A previously damaged file may have been repaired manually or by
            # a later artifact restore; revalidate and release it automatically.
            quality["status"] = "passed"
            quality.pop("reason", None)
            quality["checked_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            _atomic_write_json(quality_path, quality)

        pending.append(video)

    return pending


def ensure_metadata():
    if os.path.exists(METADATA_FILE):
        meta = load_metadata(METADATA_FILE)
        if meta:
            return meta

    log("🤖 Gerando metadados virais com Gemini AI...")
    return generate_metadata_batch(VIDEO_DIR)


def _find_metadata_for_video(metadata_list: List[Dict[str, Any]], video: str) -> Dict[str, Any] | None:
    for m in metadata_list:
        if m.get('filename') == video:
            return m
    return None


def _upload_with_retry(youtube, video_path: str, meta: Dict[str, Any], lang_code: str):
    """
    Perform one upload-session attempt. The underlying uploader already retries
    transient 5xx/network failures on the same resumable session. Starting a
    second fresh session after an ambiguous failure can duplicate a published video.
    """
    try:
        response = upload_video(
            youtube=youtube,
            video_path=video_path,
            title=meta.get('title'),
            description=meta.get('description'),
            tags=meta.get('tags', []),
            privacy='public',
            default_language=lang_code,
            default_audio_language=lang_code
        )
        if response:
            return response, None
        return None, "Upload returned no response"
    except UploadOutcomeUncertain as exc:
        return None, f"UNCERTAIN::{exc}"
    except Exception as exc:
        return None, str(exc)


def _acquire_upload_lock() -> bool:
    os.makedirs(VIDEO_DIR, exist_ok=True)

    try:
        fd = os.open(UPLOAD_LOCK_FILE, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            with open(UPLOAD_LOCK_FILE, "r", encoding="utf-8") as handle:
                owner_pid = int(handle.read().strip())
            if owner_pid <= 0:
                raise ValueError("invalid lock PID")
        except Exception:
            try:
                lock_age = time.time() - os.path.getmtime(UPLOAD_LOCK_FILE)
            except OSError:
                return False
            if lock_age < UPLOAD_LOCK_STALE_SECONDS:
                log("❌ Upload lock is unreadable but recent; refusing a concurrent upload.")
                return False
            log("⚠️ Reclaiming an aged upload lock with missing/invalid owner metadata.")
            try:
                os.remove(UPLOAD_LOCK_FILE)
            except OSError:
                return False
            return _acquire_upload_lock()

        try:
            os.kill(owner_pid, 0)
            log(f"⏸️ Another upload process is already running (PID {owner_pid}).")
            return False
        except ProcessLookupError:
            try:
                os.remove(UPLOAD_LOCK_FILE)
            except OSError:
                return False
            return _acquire_upload_lock()
        except PermissionError:
            log(f"⏸️ Upload lock belongs to PID {owner_pid}; permission denied while checking it.")
            return False
        except OSError:
            log("⏸️ Cannot verify upload-lock owner; refusing to risk a duplicate upload.")
            return False

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
    except Exception:
        try:
            os.remove(UPLOAD_LOCK_FILE)
        except OSError:
            pass
        return False

    return True


def _release_upload_lock() -> None:
    try:
        if not os.path.exists(UPLOAD_LOCK_FILE):
            return
        with open(UPLOAD_LOCK_FILE, "r", encoding="utf-8") as handle:
            owner_pid = int(handle.read().strip())
        if owner_pid == os.getpid():
            os.remove(UPLOAD_LOCK_FILE)
        else:
            log("⚠️ Upload lock ownership changed; leaving it untouched.")
    except Exception as exc:
        log(f"⚠️ Could not clear upload lock: {exc}")


def _upload_batch_locked(count=DEFAULT_VIDEOS_PER_DAY):
    state = AutomationState.load()
    # Resolve stale uncertainty markers before calculating the available quota.
    pending = get_pending_videos()
    uncertain_reserved = len(load_uncertain_uploads())
    allowed = max(0, min(count, state.remaining_publish_slots - uncertain_reserved))
    if allowed <= 0:
        log(
            f"⏸️ Sem slots seguros restantes neste ciclo; "
            f"{uncertain_reserved} upload(s) aguardam reconciliação. {state.summarize()}"
        )
        state.save()
        return 0

    if not pending:
        log("✅ Todos os vídeos já foram enviados! Nada a fazer.")
        state.save()
        save_run_report({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "status": "idle",
            "reason": "no_pending_videos",
            "state": state.summarize(),
            "pending_before": 0,
            "pending_after": 0,
            "requested": count,
            "allowed": allowed,
            "published": 0,
            "failed": [],
        })
        return 0

    batch = pending[:allowed]
    log(f"📤 Enviando {len(batch)} de {len(pending)} vídeos pendentes...")
    log(f"📦 Orçamento atual: {state.summarize()}")

    metadata_list = ensure_metadata()

    log("🔐 Autenticando com YouTube...")
    youtube = authenticate()
    if not youtube:
        log("❌ Falha na autenticação!")
        return 1

    history = load_history()
    success = 0
    failed: List[Dict[str, str]] = []

    for i, video in enumerate(batch, 1):
        reserved_now = len(load_uncertain_uploads())
        if state.remaining_publish_slots - reserved_now <= 0:
            log("⏸️ Limite seguro do ciclo atingido; parando uploads.")
            break

        video_path = os.path.join(VIDEO_DIR, video)

        meta = _find_metadata_for_video(metadata_list, video)
        if not meta:
            meta = {
                "title": f"🔥 {os.path.splitext(video)[0].replace('_', ' ')}",
                "description": "Segue pra mais! 🔔\n\n#Shorts #Viral #FYP #ForYou",
                "tags": ["shorts", "viral", "fyp", "foryou", "trending", "facts"]
            }

        log(f"\n{'═' * 50}")
        log(f"📤 Upload {i}/{len(batch)}: {video}")
        log(f"📝 Título: {meta.get('title')}")
        log(f"🏷️  Tags: {', '.join(meta.get('tags', [])[:8])}...")

        lang_code = meta.get('language') or 'pt-BR'
        # Persist an in-progress marker before the network call. If the process
        # is killed after YouTube accepts the upload but before a response arrives,
        # the next run will not blindly start a duplicate upload.
        _set_upload_attempt(video, "in_progress")
        try:
            _persist_upload_reservation()
        except Exception:
            # Do not contact YouTube unless the reservation is durable in CI.
            _remove_upload_attempt(video)
            raise
        response, error = _upload_with_retry(youtube, video_path, meta, lang_code)

        if response:
            success += 1
            state.record_publications(1)
            history_entry = {
                "filename": video,
                "video_id": response.get('id'),
                "title": meta.get('title'),
                "url": f"https://youtu.be/{response.get('id')}",
                "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            history.append(history_entry)
            save_history(history)
            state.save()
            _remove_upload_attempt(video)
            log(f"🎉 Enviado! https://youtu.be/{response.get('id')}")
        else:
            failed.append({
                "filename": video,
                "error": error or "unknown_error"
            })
            if error and error.startswith("UNCERTAIN::"):
                _set_upload_attempt(
                    video,
                    "uncertain",
                    error[len("UNCERTAIN::"):],
                )
                log(f"⚠️ Resultado incerto para {video}; suspenso de novas tentativas automáticas.")
                # Do not use another publish slot while this result could already
                # have reached YouTube.
                break
            else:
                _remove_upload_attempt(video)
                log(f"❌ Falha final no upload: {video}")

        if i < len(batch) and state.remaining_publish_slots > 0:
            log(f"⏳ Aguardando {DELAY_BETWEEN_UPLOADS}s...")
            time.sleep(DELAY_BETWEEN_UPLOADS)

    remaining = len(pending) - success
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": "completed" if not failed else "partial_failure",
        "state": state.summarize(),
        "requested": count,
        "allowed": allowed,
        "pending_before": len(pending),
        "pending_after": max(0, remaining),
        "published": success,
        "failed": failed,
    }
    save_run_report(report)

    log(f"\n{'═' * 50}")
    log(f"📊 Resultado: {success}/{len(batch)} enviados hoje")
    log(f"📦 Restantes: {remaining} vídeos")
    log(f"📦 Estado final: {state.summarize()}")
    if failed:
        log(f"⚠️ Falhas: {', '.join(item['filename'] for item in failed)}")

    if remaining > 0:
        days_left = (remaining + DEFAULT_VIDEOS_PER_DAY - 1) // DEFAULT_VIDEOS_PER_DAY
        log(f"📅 Previsão: mais {days_left} dia(s) para completar")

    return 0 if success == len(batch) else 1


def upload_batch(count=DEFAULT_VIDEOS_PER_DAY):
    if not _acquire_upload_lock():
        log("❌ Upload batch not started because another upload owns the lock.")
        return 1

    try:
        return _upload_batch_locked(count)
    finally:
        _release_upload_lock()


def show_status():
    all_videos = sorted([f for f in os.listdir(VIDEO_DIR) if f.lower().endswith('.mp4')]) if os.path.exists(VIDEO_DIR) else []
    history = load_history()
    pending = get_pending_videos()
    state = AutomationState.load()
    report = load_run_report()
    uncertain_uploads = load_uncertain_uploads()

    print()
    print("═" * 50)
    print("  📊 STATUS DO UPLOAD AGENDADO")
    print("═" * 50)
    print(f"  Total de vídeos:    {len(all_videos)}")
    print(f"  ✅ Enviados:        {len(history)}")
    print(f"  ⏳ Pendentes:       {len(pending)}")
    print(f"  ⚠️ Resultado incerto: {len(uncertain_uploads)}")
    print(f"  📅 Ritmo:           {state.max_videos}/ciclo")
    print(f"  📦 Estado:          {state.summarize()}")

    if report:
        print(f"  🧾 Último ciclo:     {report.get('status', 'N/A')}")
        print(f"  📤 Publicados:       {report.get('published', 0)}")
        if report.get('failed'):
            print(f"  ⚠️ Falhas:           {len(report['failed'])}")

    if pending:
        days_left = (len(pending) + max(1, state.max_videos) - 1) // max(1, state.max_videos)
        print(f"  🏁 Conclusão em:    ~{days_left} dia(s)")

    if history:
        print(f"\n  📋 Últimos enviados:")
        for entry in history[-4:]:
            if isinstance(entry, dict):
                print(f"     • {entry.get('title', 'N/A')}")
                print(f"       {entry.get('url', 'N/A')} ({entry.get('uploaded_at', '')})")

    if pending:
        print(f"\n  ⏭️  Próximos na fila:")
        for v in pending[:state.max_videos]:
            print(f"     • {v}")

    print()
    print("═" * 50)


def setup_cron():
    cron_cmd = f"0 10 * * * cd {PROJECT_DIR} && /usr/bin/python3 {PROJECT_DIR}/upload_scheduled.py >> {SCHEDULE_LOG} 2>&1"

    result = subprocess.run(['crontab', '-l'], capture_output=True, text=True)
    existing = result.stdout if result.returncode == 0 else ""

    if 'upload_scheduled.py' in existing:
        print("⚠️  Cron já configurado! Entrada existente:")
        for line in existing.split('\n'):
            if 'upload_scheduled' in line:
                print(f"   {line}")
        return

    new_crontab = existing.rstrip() + "\n" + cron_cmd + "\n"
    process = subprocess.run(['crontab', '-'], input=new_crontab, capture_output=True, text=True)

    if process.returncode == 0:
        print("✅ Cron configurado com sucesso!")
        print(f"   📅 Rodará todo dia às 10:00")
        print(f"   📝 Log em: {SCHEDULE_LOG}")
    else:
        print(f"❌ Erro ao configurar cron: {process.stderr}")


def main():
    parser = argparse.ArgumentParser(description="Upload agendado de YouTube Shorts")
    parser.add_argument("--setup-cron", action="store_true", help="Configurar cron automático (todo dia 10h)")
    parser.add_argument("--status", action="store_true", help="Mostrar progresso dos uploads")
    parser.add_argument("--count", type=int, default=DEFAULT_VIDEOS_PER_DAY, help=f"Quantos vídeos enviar agora (padrão: {DEFAULT_VIDEOS_PER_DAY})")

    args = parser.parse_args()

    if args.status:
        show_status()
        return 0

    if args.setup_cron:
        setup_cron()
        return 0

    log("\n🎬 AutoShorts AI — Upload Agendado")
    log(f"📅 Meta: {args.count} vídeos por execução\n")
    return upload_batch(args.count)


if __name__ == "__main__":
    sys.exit(main())