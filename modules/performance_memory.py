"""Persistent performance memory for post-publish Shorts learning."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Sequence

PERFORMANCE_MEMORY_FILE = os.path.join(os.getcwd(), "assets", "final", "performance_memory.json")

CURIOUS_WORDS = (
    "why",
    "how",
    "secret",
    "never",
    "impossible",
    "discovered",
    "surprising",
    "did you know",
)
RECENT_PENALTY = 0.3
NOVELTY_BONUS = 0.2
PUBLISH_BONUS = 0.08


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


def load_performance_memory() -> Dict[str, Any]:
    return _load_json(PERFORMANCE_MEMORY_FILE)


def _topic_stats_bucket(data: Dict[str, Any], topic: str) -> Dict[str, Any]:
    normalized = _normalize_topic(topic)
    bucket = data.setdefault(
        normalized,
        {
            "topic": str(topic).strip(),
            "runs": 0,
            "score_total": 0.0,
            "best_score": 0.0,
            "last_seen": None,
            "last_stage": None,
            "last_title": None,
            "last_upload_url": None,
            "publish_events": 0,
            "metrics": {
                "views": 0.0,
                "likes": 0.0,
                "comments": 0.0,
                "shares": 0.0,
                "watch_time": 0.0,
                "ctr": 0.0,
                "retention": 0.0,
            },
        },
    )
    if not bucket.get("topic"):
        bucket["topic"] = str(topic).strip()
    return bucket


def _bounded(value: float) -> float:
    return max(0.0, min(1.0, value))


def _metric_score(metrics: Dict[str, Any]) -> float:
    views = float(metrics.get("views", 0) or 0)
    likes = float(metrics.get("likes", 0) or 0)
    comments = float(metrics.get("comments", 0) or 0)
    shares = float(metrics.get("shares", 0) or 0)
    watch_time = float(metrics.get("watch_time", 0) or 0)
    ctr = float(metrics.get("ctr", 0) or 0)
    retention = float(metrics.get("retention", 0) or 0)
    title = str(metrics.get("title", "")).strip().lower()

    engagement = 0.0 if views <= 0 else (likes + (2.0 * comments) + (3.0 * shares)) / views
    score = 0.0
    score += _bounded(ctr / 20.0) * 0.25
    score += _bounded(retention / 100.0) * 0.35
    score += _bounded(engagement * 12.0) * 0.25
    score += _bounded(watch_time / 60.0) * 0.15
    if title and any(word in title for word in CURIOUS_WORDS):
        score += 0.05
    return _bounded(score)


def _title_overlap_score(candidate: str, title: str) -> float:
    candidate_tokens = {token for token in _normalize_topic(candidate).split() if token}
    title_tokens = {token for token in _normalize_topic(title).split() if token}
    if not candidate_tokens or not title_tokens:
        return 0.0
    overlap = candidate_tokens & title_tokens
    if not overlap:
        return 0.0
    return _bounded(len(overlap) / max(len(candidate_tokens), len(title_tokens)))


def record_video_performance(topic: str, **metrics: Any) -> Dict[str, Any]:
    """Persist a post-publish performance signal for a topic."""

    data = load_performance_memory()
    bucket = _topic_stats_bucket(data, topic)

    metric_score = _metric_score(metrics)
    bucket["runs"] += 1
    bucket["score_total"] += metric_score
    bucket["best_score"] = max(float(bucket.get("best_score", 0.0) or 0.0), metric_score)
    bucket["last_seen"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bucket["last_stage"] = str(metrics.get("stage") or bucket.get("last_stage") or "performance")
    if metrics.get("title"):
        bucket["last_title"] = str(metrics["title"]).strip()

    stored_metrics = bucket.setdefault("metrics", {})
    for key in ("views", "likes", "comments", "shares", "watch_time", "ctr", "retention"):
        incoming = metrics.get(key)
        if incoming is None:
            continue
        stored_metrics[key] = float(stored_metrics.get(key, 0.0) or 0.0) + float(incoming or 0.0)

    data[_normalize_topic(topic)] = bucket
    _save_json(PERFORMANCE_MEMORY_FILE, data)
    return bucket


def record_publish_event(
    topic: str,
    *,
    title: str | None = None,
    url: str | None = None,
    stage: str = "uploaded",
) -> Dict[str, Any]:
    """Persist a lightweight publish marker without affecting performance scoring."""

    data = load_performance_memory()
    bucket = _topic_stats_bucket(data, topic)
    bucket["publish_events"] = int(bucket.get("publish_events", 0) or 0) + 1
    bucket["last_seen"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bucket["last_stage"] = stage or bucket.get("last_stage") or "uploaded"
    if title:
        bucket["last_title"] = str(title).strip()
    if url:
        bucket["last_upload_url"] = str(url).strip()
    data[_normalize_topic(topic)] = bucket
    _save_json(PERFORMANCE_MEMORY_FILE, data)
    return bucket


def _topic_performance_score(bucket: Dict[str, Any]) -> float:
    runs = max(int(bucket.get("runs", 0) or 0), 1)
    avg_score = float(bucket.get("score_total", 0.0) or 0.0) / runs
    publish_events = int(bucket.get("publish_events", 0) or 0)
    publish_bonus = min(publish_events * PUBLISH_BONUS, 0.2)
    return max(0.0, min(1.0, avg_score + publish_bonus))


def rank_topics(candidates: Sequence[str], recent_topics: Iterable[str] | None = None) -> List[Dict[str, Any]]:
    """Rank topic candidates using performance memory, novelty, and curiosity markers."""

    recent_keys = {_normalize_topic(topic) for topic in (recent_topics or [])}
    data = load_performance_memory()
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
        history = _topic_performance_score(bucket)
        title_boost = _title_overlap_score(topic, str(bucket.get("last_title") or ""))
        curiosity = 0.15 if any(word in normalized for word in CURIOUS_WORDS) else 0.0
        novelty = NOVELTY_BONUS if normalized not in recent_keys else -RECENT_PENALTY
        usage_penalty = min(0.1 * int(bucket.get("runs", 0) or 0), 0.25)
        score = max(0.0, min(1.0, history * 0.58 + title_boost * 0.1 + curiosity + novelty - usage_penalty))
        ranked.append(
            {
                "topic": topic,
                "score": round(score, 4),
                "history": round(history, 4),
                "runs": int(bucket.get("runs", 0) or 0),
            }
        )

    ranked.sort(key=lambda item: (item["score"], item["history"], item["topic"].lower()), reverse=True)
    return ranked


def best_topic(candidates: Sequence[str], recent_topics: Iterable[str] | None = None) -> str:
    ranked = rank_topics(candidates, recent_topics)
    if ranked:
        return ranked[0]["topic"]
    recent_keys = {_normalize_topic(topic) for topic in (recent_topics or [])}
    fallback = [candidate for candidate in candidates if _normalize_topic(candidate) not in recent_keys]
    return fallback[0] if fallback else (candidates[0] if candidates else "Why humans yawn")
