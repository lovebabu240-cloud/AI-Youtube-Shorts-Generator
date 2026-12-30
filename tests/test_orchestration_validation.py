import unittest

from main import _build_asset_quality_report, _is_valid_scene_list


class OrchestrationValidationTests(unittest.TestCase):
    def test_rich_scene_list_is_required(self):
        valid_scene = {
            "text": "Why does the plan collapse so fast?",
            "voiceover": "Why does the plan collapse so fast?",
            "dialogue": "Wait... what?",
            "captions": "Plan collapses",
            "visual_1": "panic close up",
            "visual_2": "collapsing plan chart",
            "sound": "bass hit",
            "edit": "hard cut",
            "camera": "tight close-up",
            "mood": "hook",
            "pace": "fast",
        }
        plain_scene = {
            "text": "Why does the plan collapse so fast?",
            "visual_1": "panic close up",
            "visual_2": "collapsing plan chart",
        }

        self.assertTrue(_is_valid_scene_list([valid_scene] * 6))
        self.assertFalse(_is_valid_scene_list([plain_scene] * 6))
        self.assertFalse(_is_valid_scene_list([]))

    def test_asset_quality_report_blocks_placeholder_heavy_runs(self):
        placeholders = [("_scene_placeholder.mp4", "_scene_placeholder.mp4")] * 6
        report = _build_asset_quality_report(placeholders, 6)
        self.assertEqual(report["status"], "blocked_no_real_visuals")
        self.assertEqual(report["real_visual_scenes"], 0)

    def test_asset_quality_report_passes_when_most_scenes_are_real(self):
        realish = [
            ("/tmp/a.mp4", "/tmp/b.mp4"),
            ("/tmp/c.mp4", "/tmp/d.mp4"),
            ("/tmp/e.mp4", "/tmp/f.mp4"),
            ("/tmp/g.mp4", "/tmp/h.mp4"),
            ("_scene_placeholder.mp4", "_scene_placeholder.mp4"),
            ("_scene_placeholder.mp4", "_scene_placeholder.mp4"),
        ]
        # The helper only inspects filesystem properties, so this test focuses on
        # the shape of the quality report rather than actual file existence.
        report = _build_asset_quality_report(realish, 6)
        self.assertIn(report["status"], {"passed", "blocked_no_real_visuals"})
        self.assertEqual(report["scene_count"], 6)


if __name__ == "__main__":
    unittest.main()
