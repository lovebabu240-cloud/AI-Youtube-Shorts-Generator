import asyncio
import hashlib
import json
import tempfile
import os
import time
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from modules import automation_budget
from modules.brain import ContentBrain, _metadata_cache_key
import upload_scheduled
import daily_pipeline
import main as main_module
from modules import publisher
from modules import asset_manager
from modules import uploader as api_uploader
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

    def test_script_prompt_json_braces_do_not_break_f_string_formatting(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample_script = [{
                "id": 1,
                "text": "This is a test scene.",
                "visual_1": "test visual one",
                "visual_2": "test visual two",
                "mood": "intriguing",
            }]
            response = type("Response", (), {"text": json.dumps(sample_script)})()

            with patch("modules.brain.SCRIPT_CACHE_DIR", temp_dir), patch(
                "modules.brain._generate", return_value=response
            ) as generate:
                result = ContentBrain().generate_script("Test topic", lang="en")

        self.assertEqual(len(result), 1)
        prompt = generate.call_args.args[0]
        self.assertIn("Topic: Test topic", prompt)
        self.assertIn("Strictly in ENGLISH", prompt)
        self.assertIn('"id": 1', prompt)

    def test_generation_preflight_fails_fast_without_pexels_key(self):
        args = type("Args", (), {"upload": False})()
        upload_args = type("Args", (), {"upload": True})()
        with patch.dict(os.environ, {}, clear=True), patch.object(
            main_module.shutil, "which", return_value="/usr/bin/tool"
        ):
            problems = main_module.preflight(args)
            direct_upload_problems = main_module.preflight(upload_args)

        self.assertTrue(any("PEXELS_API_KEY is required for video generation" in item for item in problems))
        self.assertTrue(
            any("PEXELS_API_KEY is required for video generation" in item for item in direct_upload_problems)
        )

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
            ), patch.object(upload_scheduled, "UNCERTAIN_FILE", str(uncertain_path)), patch.object(
                upload_scheduled, "_validate_video_file", return_value=None
            ):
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


    def test_daily_pipeline_counts_all_blocked_quality_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_dir = Path(temp_dir)
            placeholder_video = "blocked.mp4"
            invalid_video = "damaged.mp4"
            Path(str(video_dir / placeholder_video) + ".quality.json").write_text(
                json.dumps({"status": "blocked_no_real_visuals"}),
                encoding="utf-8",
            )
            Path(str(video_dir / invalid_video) + ".quality.json").write_text(
                json.dumps({"status": "blocked_invalid_media"}),
                encoding="utf-8",
            )

            with patch.object(daily_pipeline, "FINAL_DIR", str(video_dir)), patch.object(
                daily_pipeline, "_list_final_videos", return_value={placeholder_video, invalid_video}
            ):
                self.assertEqual(
                    daily_pipeline._list_blocked_videos(),
                    {placeholder_video, invalid_video},
                )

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


    def test_direct_publisher_refuses_unresolved_hash(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "upload_ledger.json"
            ledger_path.write_text(
                json.dumps({"abc123": {"status": "in_progress"}}),
                encoding="utf-8",
            )
            video_path = Path(temp_dir) / "video.mp4"
            video_path.write_bytes(b"test")
            uploader = object.__new__(publisher.YouTubeUploader)

            with patch.object(publisher, "UPLOAD_LEDGER_PATH", str(ledger_path)), patch.object(
                publisher, "_probe_video", return_value={}
            ), patch.object(publisher, "_file_hash", return_value="abc123"):
                with self.assertRaisesRegex(RuntimeError, "unresolved"):
                    uploader.upload(
                        str(video_path),
                        title="Test",
                        description="Test",
                    )

    def test_direct_publisher_corrupt_ledger_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "upload_ledger.json"
            ledger_path.write_text("{bad json", encoding="utf-8")
            with patch.object(publisher, "UPLOAD_LEDGER_PATH", str(ledger_path)):
                with self.assertRaisesRegex(RuntimeError, "refusing duplicate uploads"):
                    publisher._load_ledger()

    def test_ci_reservation_is_pushed_before_scheduled_upload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "upload_uncertain.json"
            ledger_path.write_text("[]", encoding="utf-8")
            completed = [
                __import__("subprocess").CompletedProcess([], 0, "", ""),
                __import__("subprocess").CompletedProcess([], 1, "", ""),
                __import__("subprocess").CompletedProcess([], 0, "", ""),
                __import__("subprocess").CompletedProcess([], 0, "", ""),
            ]
            with patch.dict(
                "os.environ",
                {"GITHUB_ACTIONS": "true", "GITHUB_REF_NAME": "Main"},
                clear=False,
            ), patch.object(upload_scheduled, "PROJECT_DIR", temp_dir), patch.object(
                upload_scheduled, "UNCERTAIN_FILE", str(ledger_path)
            ), patch.object(
                upload_scheduled.subprocess, "run", side_effect=completed
            ) as run:
                upload_scheduled._persist_upload_reservation()

            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("user.name=github-actions[bot]", commands[2])
            self.assertIn("user.email=41898282+github-actions[bot]@users.noreply.github.com", commands[2])
            self.assertEqual(commands[-1], ["git", "push", "origin", "HEAD:Main"])


    def test_ci_direct_publisher_reservation_is_pushed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "assets" / "upload_ledger.json"
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text("{}", encoding="utf-8")
            completed = [
                __import__("subprocess").CompletedProcess([], 0, "", ""),
                __import__("subprocess").CompletedProcess([], 1, "", ""),
                __import__("subprocess").CompletedProcess([], 0, "", ""),
                __import__("subprocess").CompletedProcess([], 0, "", ""),
            ]
            with patch.dict(
                "os.environ",
                {"GITHUB_ACTIONS": "true", "GITHUB_REF_NAME": "Main"},
                clear=False,
            ), patch.object(publisher, "PROJECT_DIR", temp_dir), patch.object(
                publisher, "UPLOAD_LEDGER_PATH", str(ledger_path)
            ), patch.object(
                publisher.subprocess, "run", side_effect=completed
            ) as run:
                publisher._persist_ledger_reservation()

            commands = [call.args[0] for call in run.call_args_list]
            self.assertIn("user.name=github-actions[bot]", commands[2])
            self.assertIn("user.email=41898282+github-actions[bot]@users.noreply.github.com", commands[2])
            self.assertEqual(commands[-1], ["git", "push", "origin", "HEAD:Main"])


    def test_daily_pipeline_corrupt_upload_history_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "upload_history.json"
            history_path.write_text("{broken", encoding="utf-8")
            with patch.object(daily_pipeline, "HISTORY_FILE", str(history_path)):
                with self.assertRaisesRegex(RuntimeError, "refusing to assume videos are unpublished"):
                    daily_pipeline._load_uploaded_names()

    def test_health_report_survives_corrupt_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "upload_history.json"
            history_path.write_text("{broken", encoding="utf-8")
            report_path = Path(temp_dir) / "automation_health.json"
            state = automation_budget.AutomationState()

            with patch.object(daily_pipeline, "HISTORY_FILE", str(history_path)), patch.object(
                daily_pipeline, "UNCERTAIN_FILE", str(Path(temp_dir) / "upload_uncertain.json")
            ), patch.object(daily_pipeline, "FINAL_DIR", temp_dir), patch.object(
                daily_pipeline, "HEALTH_FILE", str(report_path)
            ), patch.object(daily_pipeline, "_list_final_videos", return_value=set()):
                daily_pipeline._write_health_report("fatal_error", state)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["pending_videos"], -1)
            self.assertEqual(report["history_entries"], -1)
            self.assertTrue(report["metric_errors"])


    def test_direct_publisher_ledger_lock_serializes_processes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "upload_ledger.json"
            lock_path = Path(temp_dir) / "upload_ledger.json.lock"
            with patch.object(publisher, "UPLOAD_LEDGER_PATH", str(ledger_path)), patch.object(
                publisher, "UPLOAD_LOCK_PATH", str(lock_path)
            ):
                self.assertTrue(publisher._acquire_upload_ledger_lock())
                self.assertFalse(publisher._acquire_upload_ledger_lock())
                publisher._release_upload_ledger_lock()
                self.assertFalse(lock_path.exists())
                self.assertTrue(publisher._acquire_upload_ledger_lock())
                publisher._release_upload_ledger_lock()

    def test_direct_publisher_recovers_dead_process_lock(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "upload_ledger.json"
            lock_path = Path(temp_dir) / "upload_ledger.json.lock"
            lock_path.write_text("99999999", encoding="utf-8")
            with patch.object(publisher, "UPLOAD_LEDGER_PATH", str(ledger_path)), patch.object(
                publisher, "UPLOAD_LOCK_PATH", str(lock_path)
            ):
                self.assertTrue(publisher._acquire_upload_ledger_lock())
                publisher._release_upload_ledger_lock()


    def test_youtube_api_timeout_is_configurable_and_has_safe_default(self):
        with patch.dict("os.environ", {"YOUTUBE_REQUEST_TIMEOUT_SECONDS": "25"}, clear=False):
            self.assertEqual(api_uploader._youtube_request_timeout(), 25.0)
            self.assertEqual(publisher._youtube_request_timeout(), 25.0)

        with patch.dict("os.environ", {"YOUTUBE_REQUEST_TIMEOUT_SECONDS": "invalid"}, clear=False):
            self.assertEqual(api_uploader._youtube_request_timeout(), 60.0)
            self.assertEqual(publisher._youtube_request_timeout(), 60.0)

        with patch.dict("os.environ", {"YOUTUBE_REQUEST_TIMEOUT_SECONDS": "0"}, clear=False):
            self.assertEqual(api_uploader._youtube_request_timeout(), 60.0)
            self.assertEqual(publisher._youtube_request_timeout(), 60.0)


    def test_unknown_resumable_upload_error_is_uncertain(self):
        class BrokenRequest:
            def next_chunk(self):
                raise RuntimeError("transport adapter failed")

        with self.assertRaises(UploadOutcomeUncertain):
            api_uploader._resumable_upload(BrokenRequest(), "video.mp4")

    def test_youtube_client_uses_authorized_timeout_transport(self):
        with patch.dict("os.environ", {"YOUTUBE_REQUEST_TIMEOUT_SECONDS": "35"}, clear=False):
            with patch.object(api_uploader.httplib2, "Http", return_value="raw-http") as http_factory, patch.object(
                api_uploader, "AuthorizedHttp", return_value="authorized-http"
            ) as authorized_factory, patch.object(api_uploader, "build", return_value="youtube-client") as build:
                self.assertEqual(api_uploader._build_youtube_client("credentials"), "youtube-client")

        http_factory.assert_called_once_with(timeout=35.0)
        authorized_factory.assert_called_once_with("credentials", http="raw-http")
        build.assert_called_once_with(
            "youtube", "v3", http="authorized-http", cache_discovery=False
        )


    def test_direct_and_scheduled_upload_chunk_sizes_are_compatible(self):
        self.assertEqual(publisher.UPLOAD_CHUNK_SIZE_BYTES, api_uploader.CHUNK_SIZE)
        self.assertEqual(publisher.UPLOAD_CHUNK_SIZE_BYTES % (256 * 1024), 0)
        self.assertGreater(publisher.MAX_UPLOAD_RETRIES, 0)


    def test_asset_manager_reuses_valid_cache_without_pexels_url(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cached = Path(temp_dir) / "scene_1_cached_a.mp4"
            cached.write_bytes(b"cached video")
            manager = object.__new__(asset_manager.AssetManager)
            manager.assets_dir = temp_dir

            with patch.object(
                asset_manager.AssetManager, "_is_usable_video_file", return_value=True
            ), patch.object(asset_manager.requests, "get") as get:
                result = manager.download_video(None, cached.name)

            self.assertEqual(result, str(cached))
            get.assert_not_called()

    def test_asset_manager_does_not_request_download_without_url_or_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = object.__new__(asset_manager.AssetManager)
            manager.assets_dir = temp_dir
            with patch.object(asset_manager.requests, "get") as get:
                self.assertIsNone(manager.download_video(None, "missing.mp4"))
            get.assert_not_called()


    def test_generation_quota_charges_attempted_runs_not_successful_files(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_generation_attempts=5,
            generated_attempts_today=0,
        )
        with patch.object(daily_pipeline, "_list_final_videos", return_value={"new.mp4"}):
            new_files = daily_pipeline._record_generated(state, set(), attempted_count=3)

        self.assertEqual(new_files, 1)
        self.assertEqual(state.generated_attempts_today, 3)


    def test_generation_preflight_failure_does_not_consume_quota(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_videos=4,
            max_generation_attempts=4,
        )
        with patch.object(automation_budget.AutomationState, "load", return_value=state), patch.object(
            daily_pipeline, "_pending_video_count", return_value=0
        ), patch.object(daily_pipeline, "_list_blocked_videos", return_value=set()), patch.object(
            daily_pipeline, "_available_publish_slots", return_value=2
        ), patch.object(daily_pipeline, "parse_main_args", return_value=[]), patch.object(
            daily_pipeline, "main_async", new=AsyncMock(return_value=1)
        ) as main_async, patch.object(daily_pipeline, "_record_generated") as record_generated, patch.object(
            daily_pipeline, "_write_health_report"
        ) as write_report, patch.object(daily_pipeline, "log"):
            result = asyncio.run(
                daily_pipeline.run_daily_pipeline(count=2, generate_only=True)
            )

        self.assertEqual(result, 1)
        self.assertEqual(state.generated_attempts_today, 0)
        self.assertEqual(main_async.await_count, 1)
        record_generated.assert_not_called()
        self.assertEqual(write_report.call_args.args[0], "generation_preflight_failed")

    def test_generate_only_skips_upload_and_propagates_generation_failure(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_videos=4,
            max_generation_attempts=4,
        )
        report = AsyncMock()
        with patch.object(automation_budget.AutomationState, "load", return_value=state), patch.object(
            daily_pipeline, "_pending_video_count", return_value=1
        ), patch.object(daily_pipeline, "_list_blocked_videos", return_value=set()), patch.object(
            daily_pipeline, "_available_publish_slots", return_value=2
        ), patch.object(daily_pipeline, "parse_main_args", return_value=[]), patch.object(
            daily_pipeline, "main_async", new=AsyncMock(side_effect=[0, 1])
        ), patch.object(daily_pipeline, "_record_generated", return_value=0), patch.object(
            daily_pipeline, "upload_batch"
        ) as upload_batch, patch.object(daily_pipeline, "_write_health_report") as write_report, patch.object(
            daily_pipeline, "log"
        ):
            result = asyncio.run(
                daily_pipeline.run_daily_pipeline(count=2, generate_only=True)
            )

        self.assertEqual(result, 1)
        upload_batch.assert_not_called()
        self.assertEqual(write_report.call_args.args[0], "generate_only_partial_failure")
        self.assertEqual(write_report.call_args.kwargs["generation_exit_code"], 1)

    def test_upload_only_fails_preflight_when_refresh_token_missing_and_queue_empty(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_videos=4,
            max_generation_attempts=4,
        )
        env = {
            "YOUTUBE_CLIENT_ID": "configured-client-id",
            "YOUTUBE_CLIENT_SECRET": "configured-client-secret",
        }
        with patch.object(automation_budget.AutomationState, "load", return_value=state), patch.dict(
            os.environ, env, clear=True
        ), patch.object(daily_pipeline, "_pending_video_count", return_value=0), patch.object(
            daily_pipeline, "_write_health_report"
        ) as write_report, patch.object(daily_pipeline, "log"):
            result = asyncio.run(
                daily_pipeline.run_daily_pipeline(count=1, upload_only=True)
            )

        self.assertEqual(result, 1)
        self.assertEqual(write_report.call_args.args[0], "upload_preflight_failed")
        self.assertIn("YOUTUBE_REFRESH_TOKEN", write_report.call_args.kwargs["error"])

    def test_upload_only_returns_failure_when_upload_batch_fails(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_videos=4,
            max_generation_attempts=4,
        )
        upload_env = {
            "YOUTUBE_CLIENT_ID": "configured-client-id",
            "YOUTUBE_CLIENT_SECRET": "configured-client-secret",
            "YOUTUBE_REFRESH_TOKEN": "configured-refresh-token",
        }
        with patch.object(automation_budget.AutomationState, "load", return_value=state), patch.dict(
            os.environ, upload_env, clear=True
        ), patch.object(daily_pipeline, "_pending_video_count", return_value=1), patch.object(
            daily_pipeline, "_list_blocked_videos", return_value=set()
        ), patch.object(
            daily_pipeline, "_available_publish_slots", return_value=1
        ), patch.object(daily_pipeline, "_load_json_list_len", return_value=0), patch.object(
            daily_pipeline, "upload_batch", return_value=1
        ), patch.object(daily_pipeline, "_record_published", return_value=0), patch.object(
            daily_pipeline, "_uncertain_upload_count", return_value=0
        ), patch.object(daily_pipeline, "_write_health_report") as write_report, patch.object(
            daily_pipeline, "log"
        ):
            result = asyncio.run(
                daily_pipeline.run_daily_pipeline(count=1, upload_only=True)
            )

        self.assertEqual(result, 1)
        self.assertEqual(write_report.call_args.args[0], "partial_failure")
        self.assertEqual(write_report.call_args.kwargs["upload_exit_code"], 1)


    def test_get_videos_uses_cached_clips_before_pexels_search(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = object.__new__(asset_manager.AssetManager)
            manager.assets_dir = temp_dir
            scene = {
                "id": 1,
                "visual_1": "neon city",
                "visual_2": "circuit board",
            }
            expected = []
            for query, suffix in (
                (scene["visual_1"], "a"),
                (scene["visual_2"], "b"),
            ):
                key = hashlib.sha256(query.casefold().encode("utf-8")).hexdigest()[:12]
                path = Path(temp_dir) / f"scene_1_{key}_{suffix}.mp4"
                path.write_bytes(b"cached video")
                expected.append(str(path))

            with patch.object(asset_manager.AssetManager, "_ensure_placeholder_clip", return_value=None), patch.object(
                asset_manager.AssetManager, "_is_usable_video_file", return_value=True
            ), patch.object(
                asset_manager.AssetManager, "search_video", side_effect=AssertionError("Pexels should not be called")
            ), patch.object(
                asset_manager.AssetManager, "download_video", side_effect=AssertionError("download should not be called")
            ):
                result = manager.get_videos([scene])

            self.assertEqual(result, [(expected[0], expected[1])])


    def test_workflow_persists_pending_videos_before_upload(self):
        workflow_path = Path(".github/workflows/generate-short.yml")
        workflow = workflow_path.read_text(encoding="utf-8")
        generation = workflow.index("python daily_pipeline.py --count \"$INPUT_COUNT\" --lang \"$INPUT_LANG\" --generate-only")
        stage = workflow.index("name: Stage pending videos for the next run")
        pending_artifact = workflow.index("name: Upload pending videos for the next run")
        upload = workflow.index("python daily_pipeline.py --count \"$INPUT_COUNT\" --lang \"$INPUT_LANG\" --upload-only")
        restore = workflow.index("name: Restore pending videos from previous run")

        self.assertLess(restore, generation)
        self.assertLess(generation, stage)
        self.assertLess(stage, pending_artifact)
        self.assertLess(pending_artifact, upload)
        self.assertIn("actions: read", workflow)
        self.assertIn("`short-${run.id}`", workflow)
        self.assertIn("name: diagnostics-short-${{ github.run_id }}", workflow)


    def test_health_report_preserves_failed_generation_phase_after_successful_upload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "automation_health.json"
            state = automation_budget.AutomationState()
            with patch.dict("os.environ", {"GITHUB_RUN_ID": "run-phase-test"}, clear=False), patch.object(
                daily_pipeline, "HEALTH_FILE", str(report_path)
            ), patch.object(daily_pipeline, "_pending_video_count", return_value=0), patch.object(
                daily_pipeline, "_list_blocked_videos", return_value=set()
            ), patch.object(daily_pipeline, "_list_final_videos", return_value=set()), patch.object(
                daily_pipeline, "_load_json_list_len", return_value=0
            ), patch.object(daily_pipeline, "_uncertain_upload_count", return_value=0):
                daily_pipeline._write_health_report(
                    "generate_only_partial_failure",
                    state,
                    check_type="generate_only",
                    generation_exit_code=1,
                )
                daily_pipeline._write_health_report(
                    "upload_only_complete",
                    state,
                    check_type="upload_only",
                    upload_exit_code=0,
                )

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "partial_failure")
            self.assertEqual(report["phase_status"], "upload_only_complete")
            self.assertTrue(
                any(
                    phase.get("status") == "generate_only_partial_failure"
                    for phase in report["phase_history"]
                )
            )


    def test_available_generation_slots_reserve_capacity_for_pending_videos(self):
        state = automation_budget.AutomationState(
            cycle_key=automation_budget._cycle_key(),
            max_videos=5,
            published_today=1,
        )
        with patch.object(daily_pipeline, "_available_publish_slots", return_value=4), patch.object(
            daily_pipeline, "_pending_video_count", return_value=2
        ):
            self.assertEqual(daily_pipeline._available_generation_slots(state), 2)


    def test_scheduled_uploader_blocks_invalid_mp4_and_writes_quality_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_dir = Path(temp_dir)
            video = video_dir / "damaged.mp4"
            video.write_bytes(b"not an mp4")
            history_path = video_dir / "upload_history.json"
            history_path.write_text("[]", encoding="utf-8")
            uncertain_path = video_dir / "upload_uncertain.json"
            uncertain_path.write_text("[]", encoding="utf-8")

            with patch.object(upload_scheduled, "VIDEO_DIR", str(video_dir)), patch.object(
                upload_scheduled, "HISTORY_FILE", str(history_path)
            ), patch.object(upload_scheduled, "UNCERTAIN_FILE", str(uncertain_path)), patch.object(
                upload_scheduled, "_validate_video_file", side_effect=ValueError("invalid container")
            ):
                self.assertEqual(upload_scheduled.get_pending_videos(), [])

            quality = json.loads(Path(str(video) + ".quality.json").read_text(encoding="utf-8"))
            self.assertEqual(quality["status"], "blocked_invalid_media")

    def test_scheduled_uploader_releases_invalid_media_block_after_repair(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_dir = Path(temp_dir)
            video = video_dir / "repaired.mp4"
            video.write_bytes(b"valid mp4 placeholder for mocked probe")
            Path(str(video) + ".quality.json").write_text(
                json.dumps({"status": "blocked_invalid_media", "reason": "old probe failure"}),
                encoding="utf-8",
            )
            history_path = video_dir / "upload_history.json"
            history_path.write_text("[]", encoding="utf-8")
            uncertain_path = video_dir / "upload_uncertain.json"
            uncertain_path.write_text("[]", encoding="utf-8")

            with patch.object(upload_scheduled, "VIDEO_DIR", str(video_dir)), patch.object(
                upload_scheduled, "HISTORY_FILE", str(history_path)
            ), patch.object(upload_scheduled, "UNCERTAIN_FILE", str(uncertain_path)), patch.object(
                upload_scheduled, "_validate_video_file", return_value=None
            ):
                self.assertEqual(upload_scheduled.get_pending_videos(), ["repaired.mp4"])

            quality = json.loads(Path(str(video) + ".quality.json").read_text(encoding="utf-8"))
            self.assertEqual(quality["status"], "passed")
            self.assertNotIn("reason", quality)


    def test_checkpoint_pruning_keeps_recent_state_and_respects_active_lock(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir) / "checkpoints"
            checkpoint_dir.mkdir()
            lock_path = checkpoint_dir / ".run.lock"
            old_checkpoint = checkpoint_dir / ("a" * 16 + ".json")
            recent_checkpoint = checkpoint_dir / ("b" * 16 + ".json")
            old_checkpoint.write_text("{}", encoding="utf-8")
            recent_checkpoint.write_text("{}", encoding="utf-8")

            old_time = time.time() - (3 * 24 * 60 * 60)
            os.utime(old_checkpoint, (old_time, old_time))

            with patch.object(main_module, "CHECKPOINT_DIR", str(checkpoint_dir)), patch.object(
                main_module, "RUN_LOCK_FILE", str(lock_path)
            ):
                main_module._prune_checkpoint_files(max_age_days=1, max_files=10)
                self.assertFalse(old_checkpoint.exists())
                self.assertTrue(recent_checkpoint.exists())

                old_during_lock = checkpoint_dir / ("c" * 16 + ".json")
                old_during_lock.write_text("{}", encoding="utf-8")
                os.utime(old_during_lock, (old_time, old_time))
                lock_path.write_text(str(os.getpid()), encoding="utf-8")
                main_module._prune_checkpoint_files(max_age_days=1, max_files=10)
                self.assertTrue(old_during_lock.exists())


    def test_published_count_reconciler_does_not_double_count_saved_uploads(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "automation_state.json"
            stale_state = automation_budget.AutomationState(
                cycle_key=automation_budget._cycle_key(),
                max_videos=3,
                published_today=0,
            )
            upload_state = automation_budget.AutomationState(
                cycle_key=automation_budget._cycle_key(),
                max_videos=3,
                published_today=1,
            )

            with patch.object(automation_budget, "STATE_FILE", state_path):
                upload_state.save()
                with patch.object(daily_pipeline, "_load_json_list_len", return_value=1):
                    self.assertEqual(daily_pipeline._record_published(stale_state, 0), 1)

                persisted = automation_budget.AutomationState.load()

            self.assertEqual(persisted.published_today, 1)
            self.assertEqual(stale_state.published_today, 1)

    def test_published_count_reconciler_applies_missing_upload_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            state_path = Path(temp_dir) / "automation_state.json"
            state = automation_budget.AutomationState(
                cycle_key=automation_budget._cycle_key(),
                max_videos=3,
                published_today=0,
            )

            with patch.object(automation_budget, "STATE_FILE", state_path):
                state.save()
                with patch.object(daily_pipeline, "_load_json_list_len", return_value=1):
                    self.assertEqual(daily_pipeline._record_published(state, 0), 1)

                persisted = automation_budget.AutomationState.load()

            self.assertEqual(persisted.published_today, 1)
            self.assertEqual(state.published_today, 1)


if __name__ == "__main__":
    unittest.main()
