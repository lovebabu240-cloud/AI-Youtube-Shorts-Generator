import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import automation_budget
from modules.brain import _metadata_cache_key
import upload_scheduled
import daily_pipeline
from modules.uploader import UploadOutcomeUncertain


class ReliabilityRegressionTests(unittest.TestCase):
    def _valid_state_payload(self):
        return {
            "timezone": automation_budget.DEFAULT_TIMEZONE,
            "cycle_mode": automation_budget.DEFAULT_CYCLE_MODE,
            "cycle_key": automation_budget._cycle_key(),
            "target_videos": 1,
            "max_videos": 3,
            "max_generation_attempts": 3,
            "generated_attempts_today": 2,
            "published_today": 1,
            "last_run_at": "",
            "last_generation_at": "",
            "last_publish_at": "",
            "notes": "",
        }

    def test_quota_state_save_is_atomic_and_round_trips(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "automation_state.json"
            state = automation_budget.AutomationState(
                cycle_key=automation_budget._cycle_key(),
                generated_attempts_today=2,
                published_today=1,
            )

            with patch.object(automation_budget, "STATE_FILE", state_path):
                state.save()
                loaded = automation_budget.AutomationState.load()

            self.assertEqual(loaded.generated_attempts_today, 2)
            self.assertEqual(loaded.published_today, 1)
            self.assertTrue(state_path.exists())
            self.assertFalse(Path(str(state_path) + ".tmp").exists())

    def test_negative_quota_counter_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "automation_state.json"
            payload = self._valid_state_payload()
            payload["published_today"] = -1
            state_path.write_text(json.dumps(payload), encoding="utf-8")

            with patch.object(automation_budget, "STATE_FILE", state_path):
                with self.assertRaises(RuntimeError):
                    automation_budget.AutomationState.load()

    def test_missing_counter_on_existing_cycle_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "automation_state.json"
            payload = self._valid_state_payload()
            del payload["published_today"]
            state_path.write_text(json.dumps(payload), encoding="utf-8")

            with patch.object(automation_budget, "STATE_FILE", state_path):
                with self.assertRaises(RuntimeError):
                    automation_budget.AutomationState.load()

    def test_metadata_cache_key_normalizes_narration_whitespace(self):
        first = _metadata_cache_key("Test Topic", "Line one   line two")
        second = _metadata_cache_key("test topic", "LINE ONE\nline two")
        self.assertEqual(first, second)

    def test_corrupt_upload_history_blocks_publishing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "upload_history.json"
            history_path.write_text("{broken json", encoding="utf-8")

            with patch.object(upload_scheduled, "HISTORY_FILE", str(history_path)):
                with self.assertRaises(RuntimeError):
                    upload_scheduled.load_history()

    def test_scheduled_uploader_skips_placeholder_and_uncertain_videos(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_dir = Path(temp_dir)
            blocked_video = video_dir / "black_screen.mp4"
            uncertain_video = video_dir / "uncertain.mp4"
            in_progress_video = video_dir / "in_progress.mp4"
            normal_video = video_dir / "normal.mp4"
            blocked_video.write_bytes(b"test")
            uncertain_video.write_bytes(b"test")
            in_progress_video.write_bytes(b"test")
            normal_video.write_bytes(b"test")

            quality_path = Path(str(blocked_video) + ".quality.json")
            quality_path.write_text(
                json.dumps({
                    "status": "blocked_no_real_visuals",
                    "scene_count": 5,
                    "real_visual_scenes": 0,
                    "placeholder_scenes": 5,
                }),
                encoding="utf-8",
            )
            history_path = video_dir / "upload_history.json"
            history_path.write_text("[]", encoding="utf-8")
            uncertain_path = video_dir / "upload_uncertain.json"
            uncertain_path.write_text(
                json.dumps([
                    {"filename": "uncertain.mp4", "status": "uncertain"},
                    {"filename": "in_progress.mp4", "status": "in_progress"},
                ]),
                encoding="utf-8",
            )

            with patch.object(upload_scheduled, "VIDEO_DIR", str(video_dir)), patch.object(
                upload_scheduled, "HISTORY_FILE", str(history_path)
            ), patch.object(upload_scheduled, "UNCERTAIN_FILE", str(uncertain_path)):
                self.assertEqual(upload_scheduled.get_pending_videos(), ["normal.mp4"])

    def test_corrupt_uncertain_upload_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            uncertain_path = Path(temp_dir) / "upload_uncertain.json"
            uncertain_path.write_text("{broken json", encoding="utf-8")
            with patch.object(upload_scheduled, "UNCERTAIN_FILE", str(uncertain_path)):
                with self.assertRaises(RuntimeError):
                    upload_scheduled.load_uncertain_uploads()

    def test_upload_outcome_uncertain_is_classified_separately(self):
        with patch.object(
            upload_scheduled,
            "upload_video",
            side_effect=UploadOutcomeUncertain("ambiguous response"),
        ):
            response, error = upload_scheduled._upload_with_retry(None, "video.mp4", {}, "en")
        self.assertIsNone(response)
        self.assertTrue(error.startswith("UNCERTAIN::"))


    def test_daily_pipeline_counts_blocked_quality_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_dir = Path(temp_dir)
            video = "blocked.mp4"
            Path(str(video_dir / video) + ".quality.json").write_text(
                json.dumps({"status": "blocked_no_real_visuals"}),
                encoding="utf-8",
            )

            with patch.object(daily_pipeline, "FINAL_DIR", str(video_dir)), patch.object(
                daily_pipeline, "_list_final_videos", return_value={video}
            ):
                self.assertEqual(daily_pipeline._list_blocked_videos(), {video})

    def test_unresolved_uploads_reduce_available_publish_slots(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            uncertain_path = Path(temp_dir) / "upload_uncertain.json"
            uncertain_path.write_text(
                json.dumps([
                    {"filename": "one.mp4", "status": "uncertain"},
                    {"filename": "two.mp4", "status": "in_progress"},
                ]),
                encoding="utf-8",
            )
            state = automation_budget.AutomationState(
                cycle_key=automation_budget._cycle_key(),
                max_videos=5,
                published_today=1,
            )

            with patch.object(daily_pipeline, "UNCERTAIN_FILE", str(uncertain_path)):
                self.assertEqual(daily_pipeline._available_publish_slots(state), 2)


if __name__ == "__main__":
    unittest.main()
