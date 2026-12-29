#!/usr/bin/env python3
"""
AutoShorts AI — Pipeline Diário de Automação Total.
1. Gerar novos vídeos com IA (IA escolhe tópicos em alta e cria roteiro, narração e edição)
2. Criar metadados virais (título, descrição e tags)
3. Fazer upload automático para o YouTube Shorts

Uso:
    python daily_pipeline.py --count 2          # Gerar e publicar até 2 vídeos agora
    python daily_pipeline.py --generate-only    # Apenas gerar sem subir
    python daily_pipeline.py --upload-only      # Apenas subir pendentes
    python daily_pipeline.py --self-check       # Verifica saúde do pipeline e grava relatório
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import datetime
from typing import Any, Dict, Set

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from main import main_async, parse_args as parse_main_args
from upload_scheduled import upload_batch, show_status, log
from modules.automation_budget import AutomationState

FINAL_DIR = os.path.join(PROJECT_DIR, "assets", "final")
HISTORY_FILE = os.path.join(FINAL_DIR, "upload_history.json")
UNCERTAIN_FILE = os.path.join(FINAL_DIR, "upload_uncertain.json")
HEALTH_FILE = os.path.join(FINAL_DIR, "automation_health.json")


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _load_json_list_len(path: str) -> int:
    if not os.path.exists(path):
        return 0
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        # -1 means the count is unknown because the ledger is damaged.
        return -1
    return len(data) if isinstance(data, list) else -1


def _load_uploaded_names() -> Set[str]:
    if not os.path.exists(HISTORY_FILE):
        return set()

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except Exception as exc:
        raise RuntimeError(
            f"Upload history is unreadable ({HISTORY_FILE}); refusing to assume videos are unpublished."
        ) from exc

    if not isinstance(raw, list):
        raise RuntimeError(
            f"Upload history has an invalid format ({HISTORY_FILE}); refusing to assume videos are unpublished."
        )

    uploaded: Set[str] = set()
    for index, entry in enumerate(raw):
        if isinstance(entry, dict):
            name = entry.get("filename")
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError(
                    f"Upload history entry {index} is invalid ({HISTORY_FILE}); refusing duplicate uploads."
                )
            uploaded.add(name)
        elif isinstance(entry, str) and entry.strip():
            uploaded.add(entry)
        else:
            raise RuntimeError(
                f"Upload history entry {index} is invalid ({HISTORY_FILE}); refusing duplicate uploads."
            )
    return uploaded


def _list_final_videos() -> Set[str]:
    if not os.path.exists(FINAL_DIR):
        return set()
    return {name for name in os.listdir(FINAL_DIR) if name.lower().endswith(".mp4")}


def _list_blocked_videos() -> Set[str]:
    blocked = set()
    for video in _list_final_videos():
        quality_path = os.path.join(FINAL_DIR, f"{video}.quality.json")
        if not os.path.exists(quality_path):
            continue
        try:
            with open(quality_path, "r", encoding="utf-8") as handle:
                quality = json.load(handle)
        except Exception:
            # An unreadable quality report must not make a video publishable.
            blocked.add(video)
            continue
        if isinstance(quality, dict) and str(quality.get("status") or "").startswith("blocked_"):
            blocked.add(video)
    return blocked


def _uncertain_upload_names() -> Set[str]:
    if not os.path.exists(UNCERTAIN_FILE):
        return set()
    try:
        with open(UNCERTAIN_FILE, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            return set(_list_final_videos())
        uploaded = _load_uploaded_names()
        return {
            entry["filename"]
            for entry in data
            if isinstance(entry, dict)
            and isinstance(entry.get("filename"), str)
            and entry["filename"] not in uploaded
        }
    except Exception:
        # Do not count an uncertain/corrupt ledger item as automatically retryable.
        return set(_list_final_videos())


def _uncertain_upload_count() -> int:
    if not os.path.exists(UNCERTAIN_FILE):
        return 0
    try:
        return len(_uncertain_upload_names())
    except Exception:
        return -1


def _available_publish_slots(state: AutomationState) -> int:
    uncertain = _uncertain_upload_count()
    if uncertain < 0:
        return 0
    return max(0, state.remaining_publish_slots - uncertain)


def _available_generation_slots(state: AutomationState) -> int:
    # Pending videos already occupy future publish capacity; do not generate a
    # new backlog larger than the remaining safe quota can process.
    return max(0, _available_publish_slots(state) - _pending_video_count())


def _pending_video_count() -> int:
    final_videos = _list_final_videos()
    uploaded = _load_uploaded_names()
    uncertain = _uncertain_upload_names()
    pending = final_videos - uploaded - uncertain
    publishable = 0

    for video in pending:
        quality_path = os.path.join(FINAL_DIR, f"{video}.quality.json")
        if os.path.exists(quality_path):
            try:
                with open(quality_path, "r", encoding="utf-8") as handle:
                    quality = json.load(handle)
            except Exception:
                continue
            if isinstance(quality, dict) and str(quality.get("status") or "").startswith("blocked_"):
                continue
        publishable += 1

    return publishable


def _record_generated(
    state: AutomationState,
    before_videos: Set[str],
    attempted_count: int,
) -> int:
    after_videos = _list_final_videos()
    new_files = len(after_videos - before_videos)

    # Charge every planned run, not only successful files. Otherwise a failing
    # batch could repeatedly consume one quota unit while attempting many videos.
    state.record_generation_attempt(max(0, attempted_count))
    state.save()
    return new_files


def _record_published(state: AutomationState, before_history_count: int) -> int:
    after_history_count = _load_json_list_len(HISTORY_FILE)
    new_published = max(0, after_history_count - before_history_count)
    state.record_publications(new_published)
    state.save()
    return new_published


def _write_health_report(status: str, state: AutomationState, **extra: Any) -> None:
    run_id = os.getenv("GITHUB_RUN_ID") or ""
    phase_history = []
    if run_id and os.path.exists(HEALTH_FILE):
        try:
            with open(HEALTH_FILE, "r", encoding="utf-8") as handle:
                previous = json.load(handle)
            if isinstance(previous, dict) and previous.get("run_id") == run_id:
                stored_history = previous.get("phase_history")
                if isinstance(stored_history, list):
                    phase_history = stored_history[-19:]
                previous_status = previous.get("phase_status") or previous.get("status")
                if previous_status:
                    phase_history.append({
                        "timestamp": previous.get("timestamp"),
                        "status": previous_status,
                        "check_type": previous.get("check_type"),
                        "exit_code": previous.get(
                            "exit_code",
                            previous.get("generation_exit_code", previous.get("upload_exit_code")),
                        ),
                        "error": previous.get("error"),
                    })
        except Exception:
            # A damaged old report must not prevent a new health report being written.
            phase_history = []

    metric_errors = []
    try:
        pending_videos = _pending_video_count()
    except Exception as exc:
        pending_videos = -1
        metric_errors.append(f"pending_videos: {exc}")

    history_entries = _load_json_list_len(HISTORY_FILE)
    if history_entries < 0:
        metric_errors.append("upload_history: unreadable or invalid")

    try:
        uncertain_uploads = _uncertain_upload_count()
    except Exception as exc:
        uncertain_uploads = -1
        metric_errors.append(f"uncertain_uploads: {exc}")
    if uncertain_uploads < 0 and not any(item.startswith("uncertain_uploads:") for item in metric_errors):
        metric_errors.append("uncertain_uploads: unreadable or invalid")

    failure_statuses = {
        "fatal_error",
        "generation_error",
        "partial_failure",
        "generate_only_partial_failure",
        "generate_only_degraded",
    }
    previous_phase_failed = any(
        isinstance(item, dict) and item.get("status") in failure_statuses
        for item in phase_history
    )
    overall_status = (
        "partial_failure"
        if status in failure_statuses or previous_phase_failed
        else status
    )

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "status": overall_status,
        "phase_status": status,
        "run_id": run_id or None,
        "phase_history": phase_history,
        "state": state.summarize(),
        "pending_videos": pending_videos,
        "quality_blocked_videos": len(_list_blocked_videos()),
        "uncertain_uploads": uncertain_uploads,
        "final_videos": len(_list_final_videos()),
        "history_entries": history_entries,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "ffprobe": shutil.which("ffprobe") is not None,
        **extra,
    }
    if metric_errors:
        report["metric_errors"] = metric_errors
    _write_json(HEALTH_FILE, report)


async def run_self_check() -> int:
    state = AutomationState.load()
    log("\n" + "═" * 60)
    log("🩺 INICIANDO SELF-CHECK DO PIPELINE")
    log(f"📦 Estado atual: {state.summarize()}")
    log("═" * 60)

    problems = []
    if shutil.which("ffmpeg") is None:
        problems.append("ffmpeg not found")
    if shutil.which("ffprobe") is None:
        problems.append("ffprobe not found")

    main_check_code = 1
    try:
        main_check_code = await main_async(parse_main_args(["--check"]))
    except Exception as exc:
        problems.append(f"main check raised: {exc}")

    if main_check_code != 0:
        problems.append("main preflight failed")

    pending = _pending_video_count()
    final_videos = len(_list_final_videos())
    history_entries = _load_json_list_len(HISTORY_FILE)
    blocked_videos = _list_blocked_videos()
    uncertain_uploads = _uncertain_upload_count()
    status = "healthy" if not problems and not blocked_videos and uncertain_uploads == 0 else "degraded"
    _write_health_report(
        status,
        state,
        check_type="self_check",
        problems=problems,
        quality_blocked_videos=len(blocked_videos),
        uncertain_uploads=uncertain_uploads,
        main_check_code=main_check_code,
        pending_videos=pending,
        final_videos=final_videos,
        history_entries=history_entries,
    )

    if problems:
        log(f"⚠️ SELF-CHECK COM PROBLEMAS: {', '.join(problems)}")
        return 1

    if blocked_videos or uncertain_uploads:
        log(
            f"⚠️ SELF-CHECK degradado: {len(blocked_videos)} vídeo(s) bloqueado(s) por qualidade; "
            f"{uncertain_uploads} upload(s) com resultado incerto."
        )
        return 0

    log("✅ Self-check concluído sem problemas.")
    return 0


async def run_daily_pipeline(count: int = 2, generate_only: bool = False, upload_only: bool = False, lang: str = "pt-BR"):
    if generate_only and upload_only:
        raise ValueError("--generate-only and --upload-only cannot be used together.")

    state = AutomationState.load()
    if upload_only:
        missing_upload_credentials = [
            key for key in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")
            if not os.getenv(key)
        ]
        if missing_upload_credentials:
            error = "Missing YouTube OAuth configuration: " + ", ".join(missing_upload_credentials)
            _write_health_report(
                "upload_preflight_failed",
                state,
                check_type="upload_only",
                error=error,
                pending_before=_pending_video_count(),
            )
            log(f"❌ {error}. Upload phase blocked before checking the queue.")
            return 1

    log("\n" + "═" * 60)
    log(f"🚀 INICIANDO PIPELINE DIÁRIO AUTÔNOMO [{lang}] — AUTOSHORTS AI")
    log(f"📦 Budget atual: {state.summarize()}")
    log("═" * 60)

    pending_before = _pending_video_count()
    blocked_before = _list_blocked_videos()
    publish_slots = _available_publish_slots(state)
    upload_result = 0

    # --generate-only must not upload old pending files as a side effect.
    if not generate_only and pending_before:
        if publish_slots > 0:
            log(f"\n📤 [ETAPA 0] Existem {pending_before} vídeo(s) pendente(s). Subindo antes de gerar novos.")
            before_history = _load_json_list_len(HISTORY_FILE)
            try:
                upload_result = upload_batch(count=publish_slots)
            except Exception as exc:
                upload_result = 1
                log(f"❌ [ETAPA 0] Upload falhou antes de concluir: {exc}")
            published = _record_published(state, before_history)
            log(f"✅ [ETAPA 0] Publicados agora: {published}")
            if isinstance(upload_result, int) and upload_result != 0:
                log("⚠️ [ETAPA 0] Upload retornou alerta, mas o pipeline continua.")
        else:
            upload_result = 1
            log("⚠️ [ETAPA 0] Há vídeos pendentes, mas nenhum slot seguro de publicação está disponível.")

    if upload_only:
        unresolved_uploads = _uncertain_upload_count()
        blocked_videos = _list_blocked_videos()
        pending_after = _pending_video_count()
        upload_only_failed = (
            upload_result != 0
            or unresolved_uploads != 0
            or bool(blocked_videos)
            or pending_after > 0
        )
        status = "partial_failure" if upload_only_failed else "upload_only_complete"
        _write_health_report(
            status,
            state,
            check_type="upload_only",
            pending_before=pending_before,
            pending_after=pending_after,
            published_today=state.published_today,
            upload_exit_code=upload_result,
            unresolved_uploads=unresolved_uploads,
            quality_blocked_videos=len(blocked_videos),
        )
        if upload_only_failed:
            log("⚠️ Upload-only terminou incompleto; consulte o relatório de saúde.")
            return 1
        log("✨ Etapa de upload concluída (--upload-only ativo).")
        return 0

    if _available_publish_slots(state) <= 0 or state.remaining_generation_attempts <= 0:
        log("⏸️ Orçamento do ciclo atual esgotado ou insuficiente para nova geração.")
        state.save()
        unresolved_uploads = _uncertain_upload_count()
        budget_failed = upload_result != 0 or unresolved_uploads != 0
        _write_health_report(
            "partial_failure" if budget_failed else "budget_exhausted",
            state,
            check_type="pipeline",
            pending_before=pending_before,
            upload_exit_code=upload_result,
            unresolved_uploads=unresolved_uploads,
        )
        return 1 if budget_failed else 0

    generation_count = min(state.plan_generation_count(count), _available_generation_slots(state))
    if generation_count <= 0:
        log("⏸️ Nenhuma geração planejada para este ciclo.")
        state.save()
        unresolved_uploads = _uncertain_upload_count()
        nothing_failed = upload_result != 0 or unresolved_uploads != 0
        _write_health_report(
            "partial_failure" if nothing_failed else "nothing_planned",
            state,
            check_type="pipeline",
            pending_before=pending_before,
            upload_exit_code=upload_result,
            unresolved_uploads=unresolved_uploads,
        )
        return 1 if nothing_failed else 0

    # Validate generation prerequisites before charging the planned attempt budget.
    # A preflight rejection means no generation attempt actually started.
    try:
        preflight_args = parse_main_args(["--check"])
        preflight_exit_code = await main_async(preflight_args)
    except Exception as exc:
        preflight_exit_code = 1
        log(f"❌ Geração bloqueada antes do início: falha no preflight: {exc}")

    if preflight_exit_code != 0:
        _write_health_report(
            "generation_preflight_failed",
            state,
            check_type="generate_only" if generate_only else "pipeline",
            pending_before=pending_before,
            generation_exit_code=1,
            error="Generation preflight failed; no generation quota was consumed.",
        )
        log("⚠️ Pré-requisitos de geração ausentes; nenhuma tentativa foi contabilizada.")
        return 1

    generation_exit_code = 0
    if not upload_only:
        log(f"\n🎬 [ETAPA 1/3] Gerando até {generation_count} novo(s) vídeo(s) [{lang}] com IA...")
        log("   • IA selecionando tópicos em alta")
        log("   • Gerando roteiro edutainment (Gemini)")
        log(f"   • Gerando narração em {lang} (Edge-TTS)")
        log("   • Coletando vídeos HD no Pexels")
        log("   • Renderizando vídeo final com transições e avatar (FFmpeg)...")

        before_videos = _list_final_videos()
        main_args = parse_main_args(["--runs", str(generation_count), "--lang", lang])
        try:
            exit_code = await main_async(main_args)
            generation_exit_code = 0 if exit_code == 0 else 1
            new_generated = _record_generated(state, before_videos, generation_count)
            if generation_exit_code == 0:
                log("✅ [ETAPA 1/3] Geração de vídeos concluída com sucesso!")
            else:
                log("⚠️ [ETAPA 1/3] Alguns vídeos podem não ter sido gerados completamente.")
            log(f"📦 [ETAPA 1/3] Novos arquivos gerados: {new_generated}")
        except Exception as e:
            generation_exit_code = 1
            state.record_generation_attempt(generation_count)
            state.save()
            _write_health_report(
                "generation_error",
                state,
                check_type="pipeline",
                pending_before=pending_before,
                error=str(e),
            )
            log(f"❌ [ETAPA 1/3] Erro durante a geração de vídeos: {e}")
            if generate_only:
                return 1

    if generate_only:
        newly_blocked = _list_blocked_videos() - blocked_before
        generate_only_failed = generation_exit_code != 0 or bool(newly_blocked)
        status = "generate_only_partial_failure" if generate_only_failed else "generate_only_complete"
        _write_health_report(
            status,
            state,
            check_type="generate_only",
            pending_before=pending_before,
            generation_exit_code=generation_exit_code,
            newly_quality_blocked=sorted(newly_blocked),
        )
        if newly_blocked:
            log(f"⚠️ Vídeos retidos pelo quality gate: {', '.join(sorted(newly_blocked))}")
        if generate_only_failed:
            log("⚠️ Generate-only terminou com falhas; consulte o relatório de saúde.")
            return 1
        log("✨ Etapa de geração concluída (--generate-only ativo).")
        return 0

    publish_slots = _available_publish_slots(state)
    if publish_slots <= 0:
        log("⏸️ Sem slots de publicação restantes neste ciclo; pulando upload.")
        state.save()
        status = "partial_failure" if generation_exit_code != 0 or upload_result != 0 else "no_publish_slots"
        _write_health_report(
            status,
            state,
            check_type="pipeline",
            pending_before=pending_before,
            generation_exit_code=generation_exit_code,
            upload_exit_code=upload_result,
        )
        return 1 if status == "partial_failure" else 0

    log(f"\n📤 [ETAPA 2/3 & 3/3] Enviando vídeos pendentes/gerados para o YouTube Shorts...")
    before_history = _load_json_list_len(HISTORY_FILE)
    try:
        res = upload_batch(count=publish_slots)
    except Exception as exc:
        res = 1
        log(f"❌ [ETAPA 2/3 & 3/3] Upload falhou antes de concluir: {exc}")
    published = _record_published(state, before_history)
    log(f"✅ [ETAPA 2/3 & 3/3] Publicados agora: {published}")

    newly_blocked = _list_blocked_videos() - blocked_before
    unresolved_uploads = _uncertain_upload_count()
    has_unresolved_uploads = unresolved_uploads != 0
    overall_exit_code = 1 if (
        res != 0
        or upload_result != 0
        or generation_exit_code != 0
        or newly_blocked
        or has_unresolved_uploads
    ) else 0
    final_status = "completed" if overall_exit_code == 0 else "partial_failure"
    _write_health_report(
        final_status,
        state,
        check_type="pipeline",
        pending_before=pending_before,
        published_now=published,
        generation_exit_code=generation_exit_code,
        upload_exit_code=upload_result,
        newly_quality_blocked=sorted(newly_blocked),
        unresolved_uploads=unresolved_uploads,
        exit_code=overall_exit_code,
    )

    if newly_blocked:
        log(f"⚠️ Quality gate reteve vídeos sem visuais reais: {', '.join(sorted(newly_blocked))}")
    if has_unresolved_uploads:
        log(f"⚠️ Há {unresolved_uploads} upload(s) sem confirmação; slots reservados até reconciliação.")

    log("\n" + "═" * 60)
    log("🎉 PIPELINE DIÁRIO CONCLUÍDO!")
    log("═" * 60 + "\n")
    return overall_exit_code


def _handle_fatal_error(error: Exception, check_type: str) -> int:
    message = f"Fatal pipeline error ({check_type}): {error}"
    try:
        log(f"❌ {message}")
    except Exception:
        print(f"❌ {message}")

    try:
        # Use an in-memory default only for the diagnostic report; never save it
        # over a potentially corrupted automation_state.json.
        _write_health_report(
            "fatal_error",
            AutomationState(),
            check_type=check_type,
            error=str(error),
        )
    except Exception as report_error:
        print(f"❌ Could not write fatal health report: {report_error}")

    return 1


def main():
    parser = argparse.ArgumentParser(description="Pipeline Diário Autônomo (Geração + Upload)")
    parser.add_argument("--count", type=int, default=2, help="Quantidade de vídeos a gerar e publicar por execução (padrão: 2)")
    parser.add_argument("--lang", choices=["pt-BR", "en"], default="pt-BR", help="Idioma dos vídeos gerados (padrão: pt-BR)")
    parser.add_argument("--generate-only", action="store_true", help="Apenas gerar vídeos, sem fazer upload")
    parser.add_argument("--upload-only", action="store_true", help="Apenas fazer upload dos vídeos pendentes")
    parser.add_argument("--status", action="store_true", help="Ver status dos vídeos e histórico")
    parser.add_argument("--self-check", action="store_true", help="Executa validações locais e grava relatório de saúde")

    args = parser.parse_args()

    if args.status:
        show_status()
        return 0

    if args.self_check:
        try:
            return asyncio.run(run_self_check())
        except Exception as exc:
            return _handle_fatal_error(exc, "self_check")

    try:
        return asyncio.run(run_daily_pipeline(
            count=args.count,
            generate_only=args.generate_only,
            upload_only=args.upload_only,
            lang=args.lang,
        ))
    except Exception as exc:
        return _handle_fatal_error(exc, "pipeline")


if __name__ == "__main__":
    sys.exit(main())
