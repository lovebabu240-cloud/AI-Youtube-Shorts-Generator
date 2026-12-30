import unittest

from modules.brain import ContentBrain
from modules.content_quality import ContentQualityScorer


class ShortsRichSchemaTests(unittest.TestCase):
    def test_sanitize_fills_rich_scene_fields(self):
        raw = [
            {
                "text": "Why does everything collapse so fast?",
                "visual_1": "shocked face close up",
                "visual_2": "falling tower dramatic",
            },
            {
                "text": "Then the hidden piece appears.",
                "visual_1": "hidden clue macro",
                "visual_2": "person discovering clue",
                "mood": "turn",
            },
            {
                "text": "The payoff lands at the end.",
                "visual_1": "final reveal scene",
                "visual_2": "satisfied reaction",
                "captions": "Payoff",
                "sound": "warm hit",
                "edit": "gentle fade",
                "camera": "stable wide shot",
            },
            {
                "text": "   ",
                "visual_1": "ignore",
                "visual_2": "ignore",
            },
            {
                "text": "This is another beat with enough detail to survive scoring.",
                "visual_1": "scene one",
                "visual_2": "scene two",
            },
            {
                "text": "The final beat makes sense.",
                "visual_1": "ending shot",
                "visual_2": "closing reaction",
            },
        ]

        scenes = ContentBrain._sanitize(raw)
        self.assertGreaterEqual(len(scenes), 5)
        first = scenes[0]
        self.assertTrue(first["voiceover"])
        self.assertTrue(first["dialogue"])
        self.assertTrue(first["captions"])
        self.assertTrue(first["sound"])
        self.assertTrue(first["edit"])
        self.assertTrue(first["camera"])
        self.assertIn(first["mood"], {"hook", "context", "explain", "turn", "reveal", "ending"})

    def test_rich_schema_scores_higher_than_plain_scene_text(self):
        rich_scenes = [
            {
                "id": 1,
                "text": "Why does the entire plan collapse in seconds?",
                "voiceover": "Why does the entire plan collapse in seconds?",
                "dialogue": "Wait... what?",
                "captions": "Plan collapses",
                "visual_1": "panic close up",
                "visual_2": "collapsing plan chart",
                "sound": "bass hit",
                "edit": "hard cut",
                "camera": "tight close-up",
                "mood": "hook",
                "pace": "fast",
            },
            {
                "id": 2,
                "text": "The smallest detail starts the chain reaction.",
                "voiceover": "The smallest detail starts the chain reaction.",
                "dialogue": "That tiny piece matters.",
                "captions": "Tiny detail",
                "visual_1": "small detail macro",
                "visual_2": "chain reaction graphic",
                "sound": "subtle ambient bed",
                "edit": "slow push-in",
                "camera": "medium shot",
                "mood": "context",
                "pace": "medium",
            },
            {
                "id": 3,
                "text": "Now the story turns and everything looks different.",
                "voiceover": "Now the story turns and everything looks different.",
                "dialogue": "That changes everything.",
                "captions": "The turn",
                "visual_1": "turning point graphic",
                "visual_2": "surprised reaction",
                "sound": "whoosh",
                "edit": "whip pan",
                "camera": "dramatic zoom",
                "mood": "turn",
                "pace": "fast",
            },
            {
                "id": 4,
                "text": "The reveal finally makes the setup pay off.",
                "voiceover": "The reveal finally makes the setup pay off.",
                "dialogue": "Now it makes sense.",
                "captions": "Payoff",
                "visual_1": "reveal moment",
                "visual_2": "satisfied reaction",
                "sound": "riser",
                "edit": "glitch cut",
                "camera": "slow push-in",
                "mood": "reveal",
                "pace": "medium",
            },
            {
                "id": 5,
                "text": "The ending leaves one clean idea in the viewer's head.",
                "voiceover": "The ending leaves one clean idea in the viewer's head.",
                "dialogue": "That is the whole point.",
                "captions": "Clean ending",
                "visual_1": "summary card",
                "visual_2": "final reaction",
                "sound": "warm resolve hit",
                "edit": "gentle fade",
                "camera": "stable wide shot",
                "mood": "ending",
                "pace": "slow",
            },
            {
                "id": 6,
                "text": "Everything resolves because the structure kept moving.",
                "voiceover": "Everything resolves because the structure kept moving.",
                "dialogue": "And that is why it works.",
                "captions": "Structure wins",
                "visual_1": "moving structure graphic",
                "visual_2": "satisfied audience",
                "sound": "soft landing",
                "edit": "hold frame",
                "camera": "medium shot",
                "mood": "ending",
                "pace": "slow",
            },
        ]

        plain_scenes = [
            {"id": i + 1, "text": f"Scene {i + 1} has no depth.", "visual_1": "shot one", "visual_2": "shot two"}
            for i in range(6)
        ]

        rich_score = ContentQualityScorer.score_script(rich_scenes)
        plain_score = ContentQualityScorer.score_script(plain_scenes)

        self.assertEqual(rich_score["status"], "passed")
        self.assertGreater(rich_score["score"], plain_score["score"])


if __name__ == "__main__":
    unittest.main()
