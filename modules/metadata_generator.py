"""
Gerador de metadados para YouTube Shorts usando Gemini AI.
Cria títulos, descrições e tags otimizados para SEO automaticamente.
"""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
from google import genai

load_dotenv()

DEFAULT_MODEL = "gemini-3.8-flash"
LEGACY_MODEL_ALIASES = {"gemini-3.5-flash": "gemini-3.8-flash"}
MAX_API_RETRIES = 3
MAX_JSON_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.5


def _get_client() -> genai.Client:
    """Retorna o cliente do Gemini configurado com a API key."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY não definida. Adicione ao seu arquivo .env antes de rodar."
        )
    return genai.Client(api_key=api_key)


def _get_model() -> str:
    """Retorna o modelo do Gemini a ser utilizado."""
    configured = (os.getenv("GEMINI_MODEL") or DEFAULT_MODEL).strip()
    model = LEGACY_MODEL_ALIASES.get(configured, configured)
    if model != configured:
        print(
            f"⚠️ GEMINI_MODEL '{configured}' is no longer in the current model catalogue; using '{model}'."
        )
    return model


def _backoff_delay(attempt: int) -> float:
    return (BACKOFF_BASE_SECONDS**attempt) + random.uniform(0, 0.5)


def _strip_markdown_fences(text: str) -> str:
    raw_text = text.strip()
    if raw_text.startswith("```json"):
        raw_text = raw_text[7:]
    if raw_text.startswith("```"):
        raw_text = raw_text[3:]
    if raw_text.endswith("```"):
        raw_text = raw_text[:-3]
    return raw_text.strip()


def _normalize_tags(tags: Any) -> List[str]:
    if isinstance(tags, list):
        normalized = [str(tag).strip() for tag in tags if str(tag).strip()]
        return normalized[:20]
    if isinstance(tags, str):
        return [part.strip() for part in tags.split(",") if part.strip()][:20]
    return []


def _fallback_metadata(topic_hint: str, video_filename: str, target_lang: str) -> Dict[str, Any]:
    topic = topic_hint[:50] or "Short viral"
    language = "en" if str(target_lang).lower() == "en" else "pt-BR"
    if language == "en":
        return {
            "title": f"✨ New Short: {topic}",
            "description": f"Watch our new Short about {topic}!\n\n#Shorts #viral #fyp #foryou",
            "tags": ["shorts", "viral", "facts", "education", "fyp"],
            "language": "en",
            "filename": video_filename,
        }
    return {
        "title": f"✨ Novo Short: {topic}",
        "description": f"Assista ao nosso novo Short sobre {topic}!\n\n#Shorts #viral #fyp #ForYou",
        "tags": ["shorts", "viral", "curiosidades", "educação", "fyp"],
        "language": "pt-BR",
        "filename": video_filename,
    }


def _build_prompt(video_filename: str, topic_hint: str, target_lang: str) -> str:
    return f"""
    Você é o MELHOR especialista em viralização de YouTube Shorts do mundo.
    Sua missão: criar metadados altamente virais para o algoritmo do YouTube.

    Nome do arquivo do vídeo: "{video_filename}"
    Tópico: "{topic_hint}"
    Idioma desejado: "{target_lang}" (Se 'auto', determine se o título/descrição devem ser em Inglês ou Português com base no contexto).

    ### REGRAS PARA VIRALIZAR:

    1. **Idioma**:
       - Se for em INGLÊS: Título, Descrição e Tags em INGLÊS. Adicione `"language": "en"`.
       - Se for em PORTUGUÊS: Título, Descrição e Tags em PORTUGUÊS. Adicione `"language": "pt-BR"`.

    2. **Título** (máximo 60 caracteres):
       - Use gatilhos mentais (curiosidade, choque, surpresa) e emoji inicial forte (🤯, ⚡, 😱, 🔥, 💀, ❌).

    3. **Descrição**:
       - Cativante, com Call-to-Action e hashtags relevantes incluindo OBRIGATORIAMENTE #Shorts #Viral #FYP #ForYou.

    4. **Tags** (15-20 tags virais):
       - Focadas no idioma e público-alvo (global para Inglês, Brasil para Português).

    ### FORMATO DE SAÍDA (JSON puro, sem markdown):
    {{
        "title": "Título com emoji",
        "description": "Descrição com hashtags",
        "tags": ["tag1", "tag2", ...],
        "language": "en" ou "pt-BR"
    }}

    Responda APENAS com o JSON válido, nada mais.
    """.strip()


def _generate_raw_metadata(client: genai.Client, model: str, prompt: str) -> str:
    last_error: Exception | None = None
    for attempt in range(MAX_API_RETRIES):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            raw_text = getattr(response, "text", "") or ""
            if raw_text.strip():
                return raw_text
            raise RuntimeError("Gemini returned an empty response.")
        except Exception as exc:
            last_error = exc
            print(f"   ⚠️  Erro na API Gemini (tentativa {attempt + 1}/{MAX_API_RETRIES}): {exc}")
            if attempt < MAX_API_RETRIES - 1:
                time.sleep(_backoff_delay(attempt + 1))
                continue
            break
    assert last_error is not None
    raise last_error


def generate_metadata(video_filename: str, target_lang: str = "auto") -> Dict[str, Any]:
    """
    Gera metadados (título, descrição, tags) usando Gemini AI
    baseado no nome do arquivo de vídeo e idioma alvo.
    """
    client = _get_client()
    model = _get_model()

    topic_hint = os.path.splitext(video_filename)[0]
    topic_hint = topic_hint.replace("_", " ").replace("-", " ").strip()
    prompt = _build_prompt(video_filename, topic_hint, target_lang)

    print(f"🤖 Gerando metadados para '{video_filename}'...")

    for attempt in range(MAX_JSON_RETRIES):
        try:
            raw_text = _generate_raw_metadata(client, model, prompt)
            metadata = json.loads(_strip_markdown_fences(raw_text))
            if not isinstance(metadata, dict):
                raise ValueError("Gemini metadata response is not an object.")

            if not all(k in metadata for k in ("title", "description", "tags")):
                print(f"   ⚠️  JSON incompleto (tentativa {attempt + 1}/{MAX_JSON_RETRIES})")
                continue

            metadata["title"] = str(metadata.get("title", "")).strip()[:100]
            metadata["description"] = str(metadata.get("description", "")).strip()
            metadata["tags"] = _normalize_tags(metadata.get("tags"))
            metadata["language"] = str(metadata.get("language") or ("en" if target_lang == "en" else "pt-BR"))

            if "#Shorts" not in metadata["description"]:
                metadata["description"] += "\n\n#Shorts"

            metadata["filename"] = video_filename
            print(f"   ✅ Título: {metadata['title']}")
            return metadata

        except json.JSONDecodeError as exc:
            print(f"   ⚠️  JSON inválido (tentativa {attempt + 1}/{MAX_JSON_RETRIES}): {exc}")
            continue
        except Exception as exc:
            print(f"   ⚠️  Erro ao processar metadados (tentativa {attempt + 1}/{MAX_JSON_RETRIES}): {exc}")
            continue

    print("   ⚠️  Usando metadados padrão (fallback)")
    fallback = _fallback_metadata(topic_hint, video_filename, target_lang)
    return fallback


def generate_metadata_batch(video_dir: str) -> List[Dict[str, Any]]:
    """
    Gera metadados para todos os vídeos .mp4 em um diretório.
    Salva os resultados em um arquivo JSON para revisão antes do upload.
    """
    if not os.path.exists(video_dir):
        print(f"❌ Diretório não encontrado: {video_dir}")
        return []

    videos = sorted([f for f in os.listdir(video_dir) if f.lower().endswith(".mp4")])
    if not videos:
        print(f"⚠️  Nenhum vídeo .mp4 encontrado em {video_dir}")
        return []

    print(f"🔍 Encontrados {len(videos)} vídeos. Iniciando geração de metadados...\n")
    metadata_list: List[Dict[str, Any]] = []
    for i, video in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] Processando...")
        metadata_list.append(generate_metadata(video))
        print()

    output_file = os.path.join(video_dir, "metadata_review.json")
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(metadata_list, handle, ensure_ascii=False, indent=4)

    print(f"💾 Metadados salvos para revisão em: {output_file}")
    print("   📋 Você pode editar o arquivo JSON antes de rodar o upload.\n")
    return metadata_list


def load_metadata(meta_file: str) -> List[Dict[str, Any]]:
    """
    Carrega metadados de um arquivo JSON previamente salvo.
    """
    if not os.path.exists(meta_file):
        print(f"❌ Arquivo de metadados não encontrado: {meta_file}")
        return []

    try:
        with open(meta_file, "r", encoding="utf-8") as handle:
            metadata_list = json.load(handle)
        if not isinstance(metadata_list, list):
            raise ValueError("metadata file must contain a list")
    except Exception as exc:
        print(f"❌ Não foi possível carregar metadados de {meta_file}: {exc}")
        return []

    print(f"📂 Metadados carregados de {meta_file} ({len(metadata_list)} entradas)")
    return metadata_list


# --- TESTE DO MÓDULO ---
if __name__ == "__main__":
    import sys

    test_dir = sys.argv[1] if len(sys.argv) > 1 else "assets/final"
    print(f"🧪 Testando geração de metadados para vídeos em: {test_dir}\n")
    results = generate_metadata_batch(test_dir)

    if results:
        print("\n📊 Resultados:")
        for meta in results:
            print(f"  🎬 {meta['filename']}")
            print(f"     Título: {meta['title']}")
            print(f"     Tags: {', '.join(meta['tags'][:5])}...")
            print()
