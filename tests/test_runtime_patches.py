import unittest
from unittest.mock import patch

from modules.brain import ContentBrain


class RuntimePatchTests(unittest.TestCase):
    def test_portuguese_fallback_is_actually_portuguese(self):
        scenes = ContentBrain()._fallback_script("honey never spoils", "pt-BR")

        self.assertGreaterEqual(len(scenes), 6)
        self.assertTrue(any("por que" in scene["text"].lower() for scene in scenes))
        self.assertTrue(any("espera" in scene["dialogue"].lower() for scene in scenes))
        self.assertTrue(any("captions" in scene and scene["captions"] for scene in scenes))
        self.assertTrue(all(scene["visual_1"] and scene["visual_2"] for scene in scenes))
        self.assertTrue(all("why does" not in scene["text"].lower() for scene in scenes))
        self.assertTrue(all("the first clue" not in scene["text"].lower() for scene in scenes))
        self.assertTrue(all("the final result" not in scene["text"].lower() for scene in scenes))
        self.assertTrue(all("why does" not in scene["dialogue"].lower() for scene in scenes))
        self.assertTrue(all("the first clue" not in scene["dialogue"].lower() for scene in scenes))
        self.assertTrue(all("the final result" not in scene["dialogue"].lower() for scene in scenes))
        self.assertTrue(all("why does" not in scene["captions"].lower() for scene in scenes))
        self.assertTrue(all("the first clue" not in scene["captions"].lower() for scene in scenes))
        self.assertTrue(all("the final result" not in scene["captions"].lower() for scene in scenes))

    def test_metadata_fallback_gets_tags_when_model_fails(self):
        brain = ContentBrain()
        script = [
            {
                "id": 1,
                "text": "Why honey never spoils still surprises experts today.",
                "voiceover": "Why honey never spoils still surprises experts today.",
                "dialogue": "Wait... what?",
                "captions": "Honey never spoils",
                "visual_1": "honey jar closeup",
                "visual_2": "science lab microscope",
                "sound": "bass hit",
                "edit": "hard cut",
                "camera": "tight close-up",
                "mood": "hook",
                "pace": "fast",
            }
        ]

        with patch("modules.brain._generate", side_effect=RuntimeError("boom")):
            metadata = brain.generate_metadata("Honey never spoils", script)

        self.assertIsInstance(metadata, dict)
        self.assertTrue(metadata["title"])
        self.assertIn("#Shorts", metadata["description"])
        self.assertGreater(len(metadata["tags"]), 0)
        self.assertIn("honey", metadata["tags"])
        self.assertIn("shorts", metadata["tags"])


if __name__ == "__main__":
    unittest.main()
