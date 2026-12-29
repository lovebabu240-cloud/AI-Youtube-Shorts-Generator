import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import learning_memory, performance_memory


class PerformanceMemoryTests(unittest.TestCase):
    def test_record_video_performance_updates_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            performance_file = Path(temp_dir) / "performance_memory.json"
            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(performance_file)):
                performance_memory.record_video_performance(
                    "Why honey never spoils",
                    views=1000,
                    likes=120,
                    comments=18,
                    shares=9,
                    watch_time=42,
                    ctr=7.5,
                    retention=68.0,
                    title="Why honey never spoils still surprises experts today",
                    stage="publish",
                )
                performance_memory.record_video_performance(
                    "Why honey never spoils",
                    views=1400,
                    likes=180,
                    comments=24,
                    shares=16,
                    watch_time=55,
                    ctr=9.2,
                    retention=74.0,
                    title="Why honey never spoils still surprises experts today",
                    stage="analytics",
                )

                data = performance_memory.load_performance_memory()
                bucket = data["why honey never spoils"]

        self.assertEqual(bucket["topic"], "Why honey never spoils")
        self.assertEqual(bucket["runs"], 2)
        self.assertGreater(bucket["score_total"], 0)
        self.assertGreater(bucket["best_score"], 0)
        self.assertEqual(bucket["last_stage"], "analytics")

    def test_learning_memory_rank_topics_uses_performance_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            performance_file = Path(temp_dir) / "performance_memory.json"
            learning_file = Path(temp_dir) / "topic_learning.json"

            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(performance_file)), patch.object(
                learning_memory, "LEARNING_MEMORY_FILE", str(learning_file)
            ):
                performance_memory.record_video_performance(
                    "Fresh science story",
                    views=2400,
                    likes=260,
                    comments=33,
                    shares=19,
                    watch_time=58,
                    ctr=10.4,
                    retention=81.0,
                    title="Fresh science story with a surprising outcome",
                    stage="analytics",
                )
                performance_memory.record_video_performance(
                    "Reused topic",
                    views=500,
                    likes=22,
                    comments=2,
                    shares=1,
                    watch_time=12,
                    ctr=2.1,
                    retention=28.0,
                    title="Reused topic",
                    stage="analytics",
                )

                ranked = learning_memory.rank_topics(
                    ["Reused topic", "Fresh science story"],
                    recent_topics=["Reused topic"],
                )

        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["topic"], "Fresh science story")
        self.assertGreater(ranked[0]["performance"], ranked[1]["performance"])

    def test_learning_memory_record_topic_performance_bridges_to_ledger(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            performance_file = Path(temp_dir) / "performance_memory.json"
            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(performance_file)):
                learning_memory.record_topic_performance(
                    "Why ice floats on water",
                    views=900,
                    likes=80,
                    comments=11,
                    shares=7,
                    watch_time=33,
                    ctr=6.8,
                    retention=61.0,
                    title="Why ice floats on water still surprises people",
                    stage="analytics",
                )

                data = performance_memory.load_performance_memory()
                bucket = data["why ice floats on water"]

        self.assertEqual(bucket["runs"], 1)
        self.assertEqual(bucket["last_stage"], "analytics")
        self.assertGreater(bucket["score_total"], 0)

    def test_record_publish_event_stores_markers_without_score(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            performance_file = Path(temp_dir) / "performance_memory.json"
            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(performance_file)):
                performance_memory.record_publish_event(
                    "Why honey never spoils",
                    title="Why honey never spoils still surprises experts today",
                    url="https://youtube.com/shorts/example",
                )

                data = performance_memory.load_performance_memory()
                bucket = data["why honey never spoils"]

        self.assertEqual(bucket["publish_events"], 1)
        self.assertEqual(bucket["last_title"], "Why honey never spoils still surprises experts today")
        self.assertEqual(bucket["last_upload_url"], "https://youtube.com/shorts/example")
        self.assertEqual(bucket["runs"], 0)
        self.assertEqual(bucket["last_stage"], "uploaded")


if __name__ == "__main__":
    unittest.main()
