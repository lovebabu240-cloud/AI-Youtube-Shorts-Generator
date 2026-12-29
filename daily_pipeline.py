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
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

from main import main_async, parse_args as parse_main_args
from upload_scheduled import upload_batch, show_status, log
from modules.automation_budget import AutomationState

FINAL_DIR = os.path.join(PROJECT_DIR, "assets", "final")
HISTORY_FILE = os.path.join(FINAL_DIR, "upload_history.json")


def _load_json_list_len(path: str) -> int:
    if not os.path.exists(path):
        return 0
    try:
        data = json.loads(open(path, "r", encoding="utf-8").read())
    except Exception:
        return 0
    return len(data) if isinstance(data, list) else 0


def _load_uploaded_names() -> set[str]:
    if not os.path.exists(HISTORY_FILE):
        return set()
    try:
        raw = json.loads(open(HISTORY_FILE, "r", encoding="utf-8").read())
    except Exception:
        return set()

    uploaded = set()
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, dict):
                name = entry.get("filename")
                if name:
                    uploaded.add(str(name))
            elif isinstance(entry, str):
                uploaded.add(entry)
    return uploaded


def _list_final_videos() -> set[str]:
    if not os.path.exists(FINAL_DIR):
        return set()
    return {
        name
        for name in os.listdir(FINAL_DIR)
        if name.lower().endswith(".mp4")
    }


def _pending_video_count() -> int:
    final_videos = _list_final_videos()
    uploaded = _load_uploaded_names()
    return len(final_videos - uploaded)


def _record_generated(state: AutomationState, before_videos: set[str]) -> int:
    after_videos = _list_final_videos()
    new_files = len(after_videos - before_videos)
    # Be conservative: if the generation stage was attempted, count that attempt
    # even when the renderer produced no new file. This avoids over-consuming API
    # credits on the next run after a partial failure.
    effective = new_files if new_files > 0 else 1
    state.record_generation_attempt(effective)
    state.save()
    return new_files


def _record_published(state: AutomationState, before_history_count: int) -> int:
    after_history_count = _load_json_list_len(HISTORY_FILE)
    new_published = max(0, after_history_count - before_history_count)
    state.record_publications(new_published)
    state.save()
    return new_published


async def run_daily_pipeline(count: int = 2, generate_only: bool = False, upload_only: bool = False, lang: str = "pt-BR"):
    state = AutomationState.load()
    log("\n" + "═" * 60)
    log(f"🚀 INICIANDO PIPELINE DIÁRIO AUTÔNOMO [{lang}] — AUTOSHORTS AI")
    log(f"📦 Budget atual: {state.summarize()}")
    log("═" * 60)

    # 0. SUBIR PENDÊNCIAS PRIMEIRO (sem gastar novas gerações)
    pending_before = _pending_video_count()
    publish_slots = state.remaining_publish_slots
    if pending_before and publish_slots > 0:
        log(f"\n📤 [ETAPA 0] Existem {pending_before} vídeo(s) pendente(s). Subindo antes de gerar novos.")
        before_history = _load_json_list_len(HISTORY_FILE)
        upload_result = upload_batch(count=publish_slots)
        published = _record_published(state, before_history)
        log(f"✅ [ETAPA 0] Publicados agora: {published}")
        # Preserve the return code for compatibility, but continue as long as the
        # pipeline has budget left.
        if isinstance(upload_result, int) and upload_result != 0:
            log("⚠️ [ETAPA 0] Upload retornou alerta, mas o pipeline continua.")

    if upload_only:
        log("✨ Etapa de upload concluída (--upload-only ativo).")
        return 0

    if state.remaining_publish_slots <= 0 or state.remaining_generation_attempts <= 0:
        log("⏸️ Orçamento do ciclo atual esgotado ou insuficiente para nova geração.")
        state.save()
        return 0

    # 1. GERAÇÃO DE VÍDEOS COM IA
    generation_count = state.plan_generation_count(count)
    if generation_count <= 0:
        log("⏸️ Nenhuma geração planejada para este ciclo.")
        state.save()
        return 0

    if not generate_only:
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
            new_generated = _record_generated(state, before_videos)
            if exit_code == 0:
                log("✅ [ETAPA 1/3] Geração de vídeos concluída com sucesso!")
            else:
                log("⚠️ [ETAPA 1/3] Alguns vídeos podem não ter sido gerados completamente.")
            log(f"📦 [ETAPA 1/3] Novos arquivos gerados: {new_generated}")
        except Exception as e:
            state.record_generation_attempt(generation_count)
            state.save()
            log(f"❌ [ETAPA 1/3] Erro durante a geração de vídeos: {e}")
            if generate_only:
                return 1

    if generate_only:
        log("✨ Etapa de geração concluída (--generate-only ativo).")
        return 0

    # 2. UPLOAD E METADADOS VIRAIS
    publish_slots = state.remaining_publish_slots
    if publish_slots <= 0:
        log("⏸️ Sem slots de publicação restantes neste ciclo; pulando upload.")
        state.save()
        return 0

    log(f"\n📤 [ETAPA 2/3 & 3/3] Enviando vídeos pendentes/gerados para o YouTube Shorts...")
    before_history = _load_json_list_len(HISTORY_FILE)
    res = upload_batch(count=publish_slots)
    published = _record_published(state, before_history)
    log(f"✅ [ETAPA 2/3 & 3/3] Publicados agora: {published}")

    log("\n" + "═" * 60)
    log("🎉 PIPELINE DIÁRIO CONCLUÍDO!")
    log("═" * 60 + "\n")
    return res


def main():
    parser = argparse.ArgumentParser(description="Pipeline Diário Autônomo (Geração + Upload)")
    parser.add_argument("--count", type=int, default=2, help="Quantidade de vídeos a gerar e publicar por execução (padrão: 2)")
    parser.add_argument("--lang", choices=["pt-BR", "en"], default="pt-BR", help="Idioma dos vídeos gerados (padrão: pt-BR)")
    parser.add_argument("--generate-only", action="store_true", help="Apenas gerar vídeos, sem fazer upload")
    parser.add_argument("--upload-only", action="store_true", help="Apenas fazer upload dos vídeos pendentes")
    parser.add_argument("--status", action="store_true", help="Ver status dos vídeos e histórico")

    args = parser.parse_args()

    if args.status:
        show_status()
        return 0

    return asyncio.run(run_daily_pipeline(
        count=args.count,
        generate_only=args.generate_only,
        upload_only=args.upload_only,
        lang=args.lang,
    ))


if __name__ == "__main__":
    sys.exit(main())
