import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import performance_memory


class PerformanceBonusTests(unittest.TestCase):
    def test_publish_events_raise_topic_rank(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_file = Path(temp_dir) / "performance_memory.json"
            with patch.object(performance_memory, "PERFORMANCE_MEMORY_FILE", str(memory_file)):
                performance_memory.record_publish_event(
                    "Why honey never spoils",
                    title="Why honey never spoils",
                    url="https://youtube.com/shorts/example",
                )

                ranked = performance_memory.rank_topics(
                    ["Fresh science story", "Why honey never spoils"],
                    recent_topics=[],
                )

        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["topic"], "Why honey never spoils")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])


if __name__ == "__main__":
    unittest.main()
