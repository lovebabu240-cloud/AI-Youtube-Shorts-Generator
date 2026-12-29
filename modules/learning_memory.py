"""Persistent topic learning helpers for unattended Shorts generation."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Sequence

from modules.performance_memory import load_performance_memory, record_video_performance

LEARNING_MEMORY_FILE = os.path.join(os.getcwd(), "assets", "final", "topic_learning.json")

CURIOUS_WORDS = ("why", "how", "secret", "never", "impossible", "discovered", "surprising", "did you know")
RECENT_PENALTY = 0.35
NOVELTY_BONUS = 0.25
PERFORMANCE_BONUS = 0.35


def _normalize_topic(topic: str) -> str:
    return " ".join(str(topic or "").strip().lower().split())


def _load_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: str, payload: Dict[str, Any]) -> None:
    temp_path = f"{path}.tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def load_topic_learning() -> Dict[str, Any]:
    return _load_json(LEARNING_MEMORY_FILE)


def _topic_stats_bucket(data: Dict[str, Any], topic: str) -> Dict[str, Any]:
    normalized = _normalize_topic(topic)
    bucket = data.setdefault(
        normalized,
        {
            "topic": str(topic).strip(),
            "runs": 0,
            "script_runs": 0,
            "metadata_runs": 0,
            "score_total": 0.0,
            "script_score_total": 0.0,
            "metadata_score_total": 0.0,
            "content_score_total": 0.0,
            "best_score": 0.0,
            "last_seen": None,
            "last_stage": None,
        },
    )
    if not bucket.get("topic"):
        bucket["topic"] = str(topic).strip()
    return bucket


def record_topic_event(
    topic: str,
    *,
    stage: str | None = None,
    script_quality: Dict[str, Any] | None = None,
    content_score: Any | None = None,
    metadata_quality: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Persist a learning event for a topic and return the updated bucket."""

    data = load_topic_learning()
    bucket = _topic_stats_bucket(data, topic)

    stage_scores: List[float] = []

    if script_quality and isinstance(script_quality, dict):
        score = float(script_quality.get("score", 0) or 0)
        bucket["script_runs"] += 1
        bucket["script_score_total"] += score
        stage_scores.append(score)

    if metadata_quality and isinstance(metadata_quality, dict):
        score = float(metadata_quality.get("score", 0) or 0)
        bucket["metadata_runs"] += 1
        bucket["metadata_score_total"] += score
        stage_scores.append(score)

    if content_score is not None:
        score = float(getattr(content_score, "total", 0) or 0) * 100.0
        bucket["content_score_total"] += score
        stage_scores.append(score)

    if stage_scores:
        bucket["runs"] += 1
        event_score = sum(stage_scores) / len(stage_scores)
        bucket["score_total"] += event_score
        bucket["best_score"] = max(float(bucket.get("best_score", 0.0) or 0.0), event_score)

    bucket["last_seen"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bucket["last_stage"] = stage or bucket.get("last_stage")

    data[_normalize_topic(topic)] = bucket
    _save_json(LEARNING_MEMORY_FILE, data)
    return bucket


def _topic_quality_score(bucket: Dict[str, Any]) -> float:
    runs = max(int(bucket.get("runs", 0) or 0), 1)
    avg_score = float(bucket.get("score_total", 0.0) or 0.0) / runs
    return avg_score / 100.0


def _topic_performance_score(bucket: Dict[str, Any]) -> float:
    runs = max(int(bucket.get("runs", 0) or 0), 1)
    avg_score = float(bucket.get("score_total", 0.0) or 0.0) / runs
    return avg_score


def record_topic_performance(topic: str, **metrics: Any) -> Dict[str, Any]:
    """Bridge post-publish results into the performance ledger."""

    return record_video_performance(topic, **metrics)


def rank_topics(candidates: Sequence[str], recent_topics: Iterable[str] | None = None) -> List[Dict[str, Any]]:
    """Rank topic candidates using memory, novelty, performance, and curiosity markers."""

    recent_keys = {_normalize_topic(topic) for topic in (recent_topics or [])}
    data = load_topic_learning()
    performance_data = load_performance_memory()
    seen = set()
    ranked: List[Dict[str, Any]] = []

    for candidate in candidates:
        topic = str(candidate).strip()
        if not topic:
            continue
        normalized = _normalize_topic(topic)
        if normalized in seen:
            continue
        seen.add(normalized)

        bucket = data.get(normalized, {})
        performance_bucket = performance_data.get(normalized, {})
        history = _topic_quality_score(bucket)
        performance = _topic_performance_score(performance_bucket)
        curiosity = 0.15 if any(word in normalized for word in CURIOUS_WORDS) else 0.0
        novelty = NOVELTY_BONUS if normalized not in recent_keys else -RECENT_PENALTY
        usage_penalty = min(0.1 * int(bucket.get("runs", 0) or 0), 0.25)
        score = max(0.0, min(1.0, history * 0.4 + performance * PERFORMANCE_BONUS + curiosity + novelty - usage_penalty))
        ranked.append(
            {
                "topic": topic,
                "score": round(score, 4),
                "history": round(history, 4),
                "performance": round(performance, 4),
                "runs": int(bucket.get("runs", 0) or 0),
            }
        )

    ranked.sort(key=lambda item: (item["score"], item["history"], item["performance"], item["topic"].lower()), reverse=True)
    return ranked


def best_topic(candidates: Sequence[str], recent_topics: Iterable[str] | None = None) -> str:
    ranked = rank_topics(candidates, recent_topics)
    if ranked:
        return ranked[0]["topic"]
    recent_keys = {_normalize_topic(topic) for topic in (recent_topics or [])}
    fallback = [candidate for candidate in candidates if _normalize_topic(candidate) not in recent_keys]
    return fallback[0] if fallback else (candidates[0] if candidates else "Why humans yawn")
