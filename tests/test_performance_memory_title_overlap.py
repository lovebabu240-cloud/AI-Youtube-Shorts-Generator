import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import performance_memory


class PerformanceMemoryTitleOverlapTests(unittest.TestCase):
    def test_rank_topics_prefers_topic_overlapping_successful_publish_title(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_file = Path(temp_dir) / "performance_memory.json"
            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(memory_file)):
                performance_memory.record_publish_event(
                    "Why honey never spoils",
                    title="Why Honey Never Spoils Explained",
                    url="https://example.com/video1",
                )
                performance_memory.record_publish_event(
                    "Random science topic",
                    title="Completely unrelated title",
                    url="https://example.com/video2",
                )

                ranked = performance_memory.rank_topics(
                    ["Random science topic", "Why honey never spoils"],
                    recent_topics=[],
                )

        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["topic"], "Why honey never spoils")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])


if __name__ == "__main__":
    unittest.main()
