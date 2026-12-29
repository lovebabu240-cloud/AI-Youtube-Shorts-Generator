import unittest

from modules.brain import ContentBrain
from modules.content_quality import ContentQualityScorer


class ContentQualityGateTests(unittest.TestCase):
    def test_blocks_weak_short_script(self):
        scenes = [
            {"id": 1, "text": "A strange thing happened.", "visual_1": "", "visual_2": "", "mood": "hook"},
            {"id": 2, "text": "It got worse quickly.", "visual_1": "storm cloud", "visual_2": "panic crowd", "mood": "context"},
            {"id": 3, "text": "Nobody expected the next part.", "visual_1": "calendar page", "visual_2": "surprised face", "mood": "turn"},
            {"id": 4, "text": "The result was surprising.", "visual_1": "chart", "visual_2": "alarm light", "mood": "turn"},
            {"id": 5, "text": "It changed everything.", "visual_1": "before after split", "visual_2": "fast motion", "mood": "ending"},
        ]

        result = ContentQualityScorer.score_script(scenes)

        self.assertEqual(result["status"], "blocked")
        self.assertLess(result["score"], 70)
        self.assertIn("too_few_scenes", result["issues"])
        self.assertIn("weak_hook", result["issues"])

    def test_passes_strong_script(self):
        scenes = [
            {
                "id": 1,
                "text": "Why scientists say honey never spoils still surprises experts today.",
                "visual_1": "honey jar closeup",
                "visual_2": "science lab microscope",
                "mood": "hook",
            },
            {
                "id": 2,
                "text": "The reason starts with moisture, chemistry, and how bees prepare each drop.",
                "visual_1": "bees in hive",
                "visual_2": "chemical diagram",
                "mood": "context",
            },
            {
                "id": 3,
                "text": "That combination makes the jar hostile to the microbes that usually cause decay.",
                "visual_1": "bacteria animation",
                "visual_2": "sealed jar",
                "mood": "explain",
            },
            {
                "id": 4,
                "text": "So the food stays stable far longer than most people expect.",
                "visual_1": "calendar pages",
                "visual_2": "fresh food shelf",
                "mood": "turn",
            },
            {
                "id": 5,
                "text": "That is why old jars can still look nearly unchanged decades later.",
                "visual_1": "old pantry jar",
                "visual_2": "time lapse clock",
                "mood": "reveal",
            },
            {
                "id": 6,
                "text": "The science is simple, but the outcome feels almost impossible.",
                "visual_1": "lab notebook",
                "visual_2": "impossible concept art",
                "mood": "ending",
            },
        ]

        result = ContentQualityScorer.score_script(scenes)

        self.assertEqual(result["status"], "passed")
        self.assertGreaterEqual(result["score"], 70)
        self.assertNotIn("weak_hook", result["issues"])

    def test_brain_sanitize_reindexes_and_trims(self):
        raw = [
            {"id": 99, "text": "  First scene  ", "visual_1": "one", "visual_2": "two", "mood": "hook"},
            {"text": "Second scene", "visual_1": "three", "visual_2": "four", "mood": "context"},
            {"text": "   ", "visual_1": "ignore", "visual_2": "ignore"},
        ]

        sanitized = ContentBrain._sanitize(raw)

        self.assertEqual(len(sanitized), 2)
        self.assertEqual(sanitized[0]["id"], 1)
        self.assertEqual(sanitized[1]["id"], 2)
        self.assertEqual(sanitized[0]["text"], "First scene")
        self.assertEqual(sanitized[1]["text"], "Second scene")

    def test_brain_quality_score_matches_gate(self):
        scenes = [
            {
                "id": 1,
                "text": "How one tiny change can rewrite the whole outcome for everyone involved.",
                "visual_1": "tiny change concept",
                "visual_2": "dramatic reveal",
                "mood": "hook",
            },
            {
                "id": 2,
                "text": "The system looks normal until the hidden variable starts to matter.",
                "visual_1": "system diagram",
                "visual_2": "hidden variable chart",
                "mood": "context",
            },
            {
                "id": 3,
                "text": "That is when the results begin to shift in a way few people predict.",
                "visual_1": "results chart",
                "visual_2": "prediction arrow",
                "mood": "turn",
            },
            {
                "id": 4,
                "text": "The mechanism is subtle, but it keeps pushing the story forward.",
                "visual_1": "subtle motion graphic",
                "visual_2": "forward arrow",
                "mood": "explain",
            },
            {
                "id": 5,
                "text": "That is why the final outcome feels bigger than the first scene suggested.",
                "visual_1": "larger outcome visual",
                "visual_2": "first scene callback",
                "mood": "reveal",
            },
            {
                "id": 6,
                "text": "A strong ending keeps the whole idea memorable and clear.",
                "visual_1": "memorable ending",
                "visual_2": "clear recap graphic",
                "mood": "ending",
            },
        ]

        result = ContentBrain()._score_script(scenes)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result, ContentQualityScorer.score_script(scenes))

    def test_brain_lightweight_optimizer_scores_strong_script_high(self):
        scenes = [
            {
                "id": 1,
                "text": "How one tiny change can rewrite the whole outcome for everyone involved.",
                "visual_1": "tiny change concept",
                "visual_2": "dramatic reveal",
                "mood": "hook",
            },
            {
                "id": 2,
                "text": "The system looks normal until the hidden variable starts to matter.",
                "visual_1": "system diagram",
                "visual_2": "hidden variable chart",
                "mood": "context",
            },
            {
                "id": 3,
                "text": "That is when the results begin to shift in a way few people predict.",
                "visual_1": "results chart",
                "visual_2": "prediction arrow",
                "mood": "turn",
            },
            {
                "id": 4,
                "text": "The mechanism is subtle, but it keeps pushing the story forward.",
                "visual_1": "subtle motion graphic",
                "visual_2": "forward arrow",
                "mood": "explain",
            },
            {
                "id": 5,
                "text": "That is why the final outcome feels bigger than the first scene suggested.",
                "visual_1": "larger outcome visual",
                "visual_2": "first scene callback",
                "mood": "reveal",
            },
            {
                "id": 6,
                "text": "A strong ending keeps the whole idea memorable and clear.",
                "visual_1": "memorable ending",
                "visual_2": "clear recap graphic",
                "mood": "ending",
            },
        ]

        content_score = ContentBrain()._score_content(scenes)

        self.assertGreaterEqual(content_score.total, 0.55)
        self.assertGreaterEqual(content_score.hook, 0.5)
        self.assertGreaterEqual(content_score.clarity, 1.0)
        self.assertGreaterEqual(content_score.visual_variety, 1.0)


if __name__ == "__main__":
    unittest.main()
