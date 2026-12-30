import unittest

from modules.brain import ContentBrain
from modules.content_quality import ContentQualityScorer


class ContentSignalsTests(unittest.TestCase):
    def test_repetitive_weak_script_is_blocked(self):
        scenes = [
            {"id": 1, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "hook"},
            {"id": 2, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "context"},
            {"id": 3, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "context"},
            {"id": 4, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "turn"},
            {"id": 5, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "turn"},
            {"id": 6, "text": "Something happened.", "visual_1": "video", "visual_2": "video", "mood": "ending"},
        ]

        gate = ContentQualityScorer.score_script(scenes)
        optimizer = ContentBrain()._score_content(scenes)

        self.assertEqual(gate["status"], "blocked")
        self.assertLess(gate["score"], 70)
        self.assertIn("weak_hook", gate["issues"])
        self.assertGreater(optimizer.retention_risk, 0.3)

    def test_generic_story_beats_are_blocked(self):
        scenes = [
            {"id": 1, "text": "The first clue is smaller than most people notice.", "visual_1": "close detail", "visual_2": "quick zoom", "mood": "hook"},
            {"id": 2, "text": "Then the pattern starts to grow and the story changes fast.", "visual_1": "pattern chart", "visual_2": "motion streaks", "mood": "context"},
            {"id": 3, "text": "That is where the twist makes everything click together.", "visual_1": "light bulb", "visual_2": "twist reveal", "mood": "turn"},
            {"id": 4, "text": "The final result is simple, sharp, and memorable.", "visual_1": "summary graphic", "visual_2": "clean ending", "mood": "reveal"},
            {"id": 5, "text": "That is the reason people keep watching until the end.", "visual_1": "watch timer", "visual_2": "people reacting", "mood": "reveal"},
            {"id": 6, "text": "It all lands exactly how you expect now.", "visual_1": "closing frame", "visual_2": "final beat", "mood": "ending"},
        ]

        gate = ContentQualityScorer.score_script(scenes)

        self.assertEqual(gate["status"], "blocked")
        self.assertLess(gate["score"], 70)
        self.assertIn("generic_story_beats", gate["issues"])

    def test_strong_script_scores_high(self):
        scenes = [
            {"id": 1, "text": "Why scientists say honey never spoils still surprises experts today.", "visual_1": "honey jar closeup", "visual_2": "science lab microscope", "mood": "hook"},
            {"id": 2, "text": "The reason starts with moisture, chemistry, and how bees prepare each drop.", "visual_1": "bees in hive", "visual_2": "chemical diagram", "mood": "context"},
            {"id": 3, "text": "That combination makes the jar hostile to the microbes that usually cause decay.", "visual_1": "bacteria animation", "visual_2": "sealed jar", "mood": "explain"},
            {"id": 4, "text": "So the food stays stable far longer than most people expect.", "visual_1": "calendar pages", "visual_2": "fresh food shelf", "mood": "turn"},
            {"id": 5, "text": "That is why old jars can still look nearly unchanged decades later.", "visual_1": "old pantry jar", "visual_2": "time lapse clock", "mood": "reveal"},
            {"id": 6, "text": "The science is simple, but the outcome feels almost impossible.", "visual_1": "lab notebook", "visual_2": "impossible concept art", "mood": "ending"},
        ]

        gate = ContentQualityScorer.score_script(scenes)
        optimizer = ContentBrain()._score_content(scenes)

        self.assertEqual(gate["status"], "passed")
        self.assertGreaterEqual(gate["score"], 70)
        self.assertGreaterEqual(optimizer.total, 0.55)
        self.assertGreaterEqual(optimizer.hook, 0.5)
        self.assertGreaterEqual(optimizer.clarity, 1.0)
        self.assertGreaterEqual(optimizer.visual_variety, 1.0)


if __name__ == "__main__":
    unittest.main()
