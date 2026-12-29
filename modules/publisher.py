import hashlib
import json
import os
import subprocess
import time
import httplib2
from datetime import datetime, timezone

from google.auth.transport.requests import Request
from google_auth_httplib2 import AuthorizedHttp
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

from modules.performance_memory import record_publish_event

# Uploading is the only scope this needs. Keeping it narrow means the consent
# screen cannot hand out read/write access to the rest of the channel.
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

TOKEN_URI = "https://oauth2.googleapis.com/token"


def _youtube_request_timeout() -> float:
    try:
        value = float(os.getenv("YOUTUBE_REQUEST_TIMEOUT_SECONDS", "60"))
        return value if value > 0 else 60.0
    except (TypeError, ValueError):
        return 60.0


def _build_youtube_client(credentials):
    timeout = _youtube_request_timeout()
    authorized_http = AuthorizedHttp(
        credentials,
        http=httplib2.Http(timeout=timeout),
    )
    return build("youtube", "v3", http=authorized_http, cache_discovery=False)


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_LEDGER_PATH = os.path.join(PROJECT_DIR, "assets", "upload_ledger.json")
UPLOAD_LOCK_PATH = f"{UPLOAD_LEDGER_PATH}.lock"
UPLOAD_LOCK_STALE_SECONDS = 6 * 60 * 60
UPLOAD_CHUNK_SIZE_BYTES = 1024 * 1024  # YouTube requires 256 KB multiples.
MAX_UPLOAD_RETRIES = 4


def _acquire_upload_ledger_lock() -> bool:
    _ensure_parent_dir(UPLOAD_LOCK_PATH)
    try:
        fd = os.open(UPLOAD_LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            with open(UPLOAD_LOCK_PATH, "r", encoding="utf-8") as handle:
                owner_pid = int(handle.read().strip())
            if owner_pid <= 0:
                raise ValueError("invalid lock PID")
        except Exception:
            try:
                age = time.time() - os.path.getmtime(UPLOAD_LOCK_PATH)
            except OSError:
                return False
            if age < UPLOAD_LOCK_STALE_SECONDS:
                return False
            try:
                os.remove(UPLOAD_LOCK_PATH)
            except OSError:
                return False
            return _acquire_upload_ledger_lock()

        try:
            os.kill(owner_pid, 0)
            return False
        except ProcessLookupError:
            try:
                os.remove(UPLOAD_LOCK_PATH)
            except OSError:
                return False
            return _acquire_upload_ledger_lock()
        except PermissionError:
            return False
        except OSError:
            return False

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            os.remove(UPLOAD_LOCK_PATH)
        except OSError:
            pass
        return False
    return True


def _release_upload_ledger_lock() -> None:
    try:
        if not os.path.exists(UPLOAD_LOCK_PATH):
            return
        with open(UPLOAD_LOCK_PATH, "r", encoding="utf-8") as handle:
            owner_pid = int(handle.read().strip())
        if owner_pid == os.getpid():
            os.remove(UPLOAD_LOCK_PATH)
    except Exception:
        # Leave an unverified lock in place; stale recovery handles abandoned files.
        pass


def _ensure_parent_dir(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _load_ledger() -> dict:
    if not os.path.exists(UPLOAD_LEDGER_PATH):
        return {}
    try:
        with open(UPLOAD_LEDGER_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        raise RuntimeError(
            f"Upload ledger is unreadable ({UPLOAD_LEDGER_PATH}); refusing duplicate uploads."
        ) from exc

    if not isinstance(data, dict) or any(not isinstance(entry, dict) for entry in data.values()):
        raise RuntimeError(
            f"Upload ledger has an invalid format ({UPLOAD_LEDGER_PATH}); refusing duplicate uploads."
        )
    return data


def _save_ledger(data: dict) -> None:
    _ensure_parent_dir(UPLOAD_LEDGER_PATH)
    temp_path = f"{UPLOAD_LEDGER_PATH}.tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, UPLOAD_LEDGER_PATH)


def _persist_ledger_reservation() -> None:
    """Push a direct-upload reservation before network transfer in GitHub Actions."""
    if os.getenv("GITHUB_ACTIONS", "").lower() != "true":
        return

    project_dir = PROJECT_DIR
    relative_path = os.path.relpath(UPLOAD_LEDGER_PATH, project_dir)
    branch = os.getenv("GITHUB_REF_NAME") or "Main"
    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")

    subprocess.run(
        ["git", "add", "-f", "--", relative_path],
        cwd=project_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    staged = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", relative_path],
        cwd=project_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    if staged.returncode == 0:
        return
    if staged.returncode != 1:
        raise RuntimeError(f"Could not inspect staged direct-upload reservation: {staged.stderr}")

    subprocess.run(
        [
            "git",
            "-c", "user.name=github-actions[bot]",
            "-c", "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-m", "chore: reserve direct YouTube upload [skip ci]", "--", relative_path,
        ],
        cwd=project_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "push", "origin", f"HEAD:{branch}"],
        cwd=project_dir,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _probe_video(path: str) -> dict:
    """Return ffprobe metadata for a local MP4, or raise on invalid media."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout or "{}")
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("ffprobe found no streams in the rendered video")
    if not any(stream.get("codec_type") == "video" for stream in streams):
        raise RuntimeError("ffprobe found no video stream in the rendered video")
    return payload


class YouTubeUploader:
    """
    Uploads a finished short to YouTube using a long-lived refresh token, so an
    unattended run never needs a browser. Run authorize_youtube.py once to mint
    that token.
    """

    def __init__(self):
        self.client_id = os.getenv("YOUTUBE_CLIENT_ID")
        self.client_secret = os.getenv("YOUTUBE_CLIENT_SECRET")
        self.refresh_token = os.getenv("YOUTUBE_REFRESH_TOKEN")

        missing = [
            name for name, value in (
                ("YOUTUBE_CLIENT_ID", self.client_id),
                ("YOUTUBE_CLIENT_SECRET", self.client_secret),
                ("YOUTUBE_REFRESH_TOKEN", self.refresh_token),
            ) if not value
        ]
        if missing:
            raise RuntimeError(
                f"{', '.join(missing)} not set. Run authorize_youtube.py once and "
                "copy the values it prints into your .env file."
            )

    def _service(self):
        credentials = Credentials(
            token=None,
            refresh_token=self.refresh_token,
            client_id=self.client_id,
            client_secret=self.client_secret,
            token_uri=TOKEN_URI,
            scopes=SCOPES,
        )
        credentials.refresh(Request(timeout=_youtube_request_timeout()))
        return _build_youtube_client(credentials)

    def upload(self, video_path, title, description, tags=None, privacy_status="private",
               category_id="27", topic=None):
        if not _acquire_upload_ledger_lock():
            raise RuntimeError("Another direct YouTube upload is already using the upload ledger.")
        try:
            return self._upload_locked(
                video_path,
                title,
                description,
                tags=tags,
                privacy_status=privacy_status,
                category_id=category_id,
                topic=topic,
            )
        finally:
            _release_upload_ledger_lock()

    def _upload_locked(self, video_path, title, description, tags=None, privacy_status="private",
                       category_id="27", topic=None):
        """
        Uploads video_path and returns the new video's URL.

        privacy_status defaults to 'private' on purpose: an unverified Google
        Cloud project has its uploads forced private anyway, and it gives you a
        chance to review before anything goes live.
        """
        if not os.path.exists(video_path):
            raise RuntimeError(f"Upload skipped: {video_path} does not exist.")

        if os.path.getsize(video_path) <= 0:
            raise RuntimeError(f"Upload skipped: {video_path} is empty.")

        try:
            _probe_video(video_path)
        except Exception as exc:
            raise RuntimeError(f"Upload skipped: {video_path} failed integrity check ({exc}).") from exc

        # YouTube truncates past these limits, so trim deliberately instead.
        title = title[:100]
        description = description[:5000]
        topic_key = str(topic or title).strip() or title

        file_hash = _file_hash(video_path)
        ledger = _load_ledger()
        if file_hash in ledger:
            existing = ledger[file_hash]
            url = existing.get("url")
            if url:
                print(f"♻️ Skipping duplicate upload for {video_path}. Reusing {url}")
                try:
                    record_publish_event(topic_key, title=title, url=url, stage="uploaded")
                except Exception as exc:
                    print(f"⚠️ Could not persist publish marker: {exc}")
                return url
            raise RuntimeError(
                f"Previous upload for {video_path} is unresolved "
                f"(status={existing.get('status', 'unknown')}); refusing automatic retry."
            )

        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": (tags or [])[:15],
                "categoryId": category_id,
            },
            "status": {
                "privacyStatus": privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

        print(f"📤 Uploading to YouTube as '{privacy_status}': {title}")

        try:
            service = self._service()
        except Exception as e:
            raise RuntimeError(f"YouTube auth failed: {e}") from e

        media = MediaFileUpload(video_path, chunksize=UPLOAD_CHUNK_SIZE_BYTES, resumable=True, mimetype="video/mp4")
        request = service.videos().insert(part="snippet,status", body=body, media_body=media)

        # Persist the attempt before network transfer. If the process exits after
        # YouTube accepts it but before the response is saved, the next run blocks
        # instead of silently creating a second upload.
        ledger[file_hash] = {
            "status": "in_progress",
            "title": title,
            "topic": topic_key,
            "video_path": os.path.abspath(video_path),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_ledger(ledger)
        try:
            _persist_ledger_reservation()
        except Exception:
            # No remote upload should begin unless the reservation is durable.
            ledger.pop(file_hash, None)
            _save_ledger(ledger)
            raise

        response = None
        errors = 0
        while response is None:
            try:
                _, response = request.next_chunk()
            except HttpError as e:
                status_code = getattr(e.resp, "status", None)
                if status_code in (500, 502, 503, 504) and errors < MAX_UPLOAD_RETRIES:
                    errors += 1
                    wait = 2 ** errors
                    print(f"   ⚠️ Transient upload error ({status_code}). Retrying same session in {wait}s...")
                    time.sleep(wait)
                    continue

                if status_code in (400, 401, 403, 405, 422):
                    # A definite rejection can safely release the reservation.
                    ledger.pop(file_hash, None)
                    _save_ledger(ledger)
                    raise RuntimeError(f"Upload rejected by YouTube: {e}") from e

                # 404/session loss and exhausted server errors can be ambiguous:
                # leave the in-progress ledger entry to suppress a duplicate retry.
                raise RuntimeError(
                    f"Upload outcome is uncertain after HTTP {status_code}: {e}"
                ) from e
            except (OSError, ConnectionError, ConnectionResetError) as e:
                errors += 1
                if errors <= MAX_UPLOAD_RETRIES:
                    wait = 2 ** errors
                    print(
                        f"   ⚠️ Transient upload transport error ({type(e).__name__}). "
                        f"Retrying same session in {wait}s..."
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(
                    "Upload outcome is uncertain after transport retries were exhausted."
                ) from e
            except Exception as e:
                # Unknown client/transport failures after a resumable request starts
                # may happen after acceptance. Never clear the reservation.
                raise RuntimeError(f"Upload outcome is uncertain: {e}") from e

        video_id = response.get("id")
        if not video_id:
            raise RuntimeError(f"Upload returned no video id: {response}")

        url = f"https://youtube.com/shorts/{video_id}"
        ledger[file_hash] = {
            "status": "uploaded",
            "url": url,
            "video_id": video_id,
            "title": title,
            "topic": topic_key,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "video_path": os.path.abspath(video_path),
        }
        _save_ledger(ledger)

        try:
            record_publish_event(topic_key, title=title, url=url, stage="uploaded")
        except Exception as exc:
            print(f"⚠️ Could not persist publish marker: {exc}")

        print(f"✅ Uploaded: {url}")
        return url