import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import learning_memory
from modules.brain import ContentBrain


class TopicLearningTests(unittest.TestCase):
    def test_record_topic_event_updates_persistent_memory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_file = Path(temp_dir) / "topic_learning.json"
            with patch.object(learning_memory, "LEARNING_MEMORY_FILE", str(memory_file)):
                learning_memory.record_topic_event(
                    "Why honey never spoils",
                    stage="script",
                    script_quality={"score": 88},
                    content_score=type("Score", (), {"total": 0.81})(),
                )
                learning_memory.record_topic_event(
                    "Why honey never spoils",
                    stage="metadata",
                    metadata_quality={"score": 91},
                )

                data = learning_memory.load_topic_learning()
                bucket = data["why honey never spoils"]

        self.assertEqual(bucket["topic"], "Why honey never spoils")
        self.assertGreaterEqual(bucket["runs"], 2)
        self.assertGreater(bucket["score_total"], 0)
        self.assertEqual(bucket["last_stage"], "metadata")

    def test_rank_topics_prefers_recently_unseen_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            memory_file = Path(temp_dir) / "topic_learning.json"
            with patch.object(learning_memory, "LEARNING_MEMORY_FILE", str(memory_file)):
                learning_memory.record_topic_event(
                    "Reused topic",
                    stage="script",
                    script_quality={"score": 96},
                )
                ranked = learning_memory.rank_topics(
                    ["Reused topic", "How honey never spoils", "Fresh science story"],
                    recent_topics=["Reused topic"],
                )

        self.assertGreaterEqual(len(ranked), 2)
        self.assertEqual(ranked[0]["topic"], "How honey never spoils")
        self.assertEqual(ranked[1]["topic"], "Fresh science story")

    def test_brain_get_trending_topic_uses_ranked_candidates(self):
        candidate_response = type(
            "Response",
            (),
            {"text": '["Repeated topic", "Why honey never spoils", "Fresh science story"]'},
        )()

        with patch("modules.brain._generate", return_value=candidate_response), patch(
            "modules.brain.rank_topics",
            return_value=[
                {"topic": "Fresh science story", "score": 0.97},
                {"topic": "Why honey never spoils", "score": 0.91},
                {"topic": "Repeated topic", "score": 0.1},
            ],
        ), patch("modules.brain._remember_topic") as remember_topic:
            topic = ContentBrain().get_trending_topic()

        self.assertEqual(topic, "Fresh science story")
        remember_topic.assert_called_once_with("Fresh science story")


if __name__ == "__main__":
    unittest.main()
