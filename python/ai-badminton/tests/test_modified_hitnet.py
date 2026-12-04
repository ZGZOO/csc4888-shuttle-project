import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

from ai_badminton import pipeline_clean as pipeline
import predict_for_monotrack as hitnet


class ModifiedHitNetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.match = Path(tmp.name) / "match with spaces"
        self.stem = "1_01_00"
        for folder in ("rally_video", "poses", "court", "ball_trajectory"):
            (self.match / folder).mkdir(parents=True)

        self.court_path = self.match / "court" / f"{self.stem}.out"
        self.six_points = "200;190\n138;333\n502;334\n436;189\n176;176\n462;176\n"
        self.court_path.write_text(self.six_points)
        self.frames = 18
        self.video_path = self.match / "rally_video" / f"{self.stem}.mp4"
        self.video_path.touch()

        self.shuttle = pd.DataFrame({
            "Frame": np.arange(self.frames),
            "X": np.linspace(320, 300, self.frames),
            "Y": np.linspace(260, 200, self.frames),
        })
        self.shuttle.to_csv(self.match / "ball_trajectory" / f"{self.stem}_ball_predict.csv", index=False)
        for side, (x, y) in (("bottom", (315, 310)), ("top", (300, 203))):
            poses = pd.DataFrame(np.tile([x, y] * 17, (self.frames, 1)))
            if side == "bottom":
                poses.insert(0, "frame", np.arange(self.frames))
                poses.iloc[0, 1] = np.nan
            poses.to_csv(self.match / "poses" / f"{self.stem}_player_{side}.csv", index=False)

    def test_six_point_and_legacy_four_point_court_files(self):
        expected = [[200, 190], [436, 189], [138, 333], [502, 334]]
        self.assertEqual(hitnet.read_court(self.court_path), expected)
        self.court_path.write_text("200;190\n436;189\n138;333\n502;334\n")
        self.assertEqual(hitnet.read_court(self.court_path), expected)
        self.court_path.write_text("200;190\n")
        with self.assertRaisesRegex(ValueError, "4 or 6"):
            hitnet.read_court(self.court_path)

    def test_match_pipeline_writes_events_and_reconstructs(self):
        writer = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
        self.assertTrue(writer.isOpened())
        try:
            for _ in range(self.frames):
                writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
        finally:
            writer.release()

        with (
            patch.object(pipeline, "load_hitnet") as load,
            patch.object(hitnet, "build_windows_from_arrays", wraps=hitnet.build_windows_from_arrays) as build,
        ):
            model = load.return_value
            model.predict.return_value = np.array([[0, 1, 0]] * 3 + [[0, 0, 1]] * 4)
            pipeline.main([str(self.match)])
            load.assert_called_once_with(pipeline.HIT_DETECTION_MODEL)
            self.assertEqual(model.predict.call_args.args[0].shape, (7, 936))
            ball_x, _, bottom, top, corners = build.call_args.args
            np.testing.assert_allclose(ball_x, self.shuttle["X"])
            np.testing.assert_array_equal(bottom[0, :3], [0, 310, 315])
            np.testing.assert_array_equal(top[0, :2], [300, 203])
            np.testing.assert_array_equal(corners, [200, 190, 436, 189, 138, 333, 502, 334])

        self.assertEqual(self.court_path.read_text(), self.six_points)
        hits = pd.read_csv(self.match / "shot" / f"{self.stem}_hit_predict.csv")
        self.assertEqual(hits.columns.tolist(), ["frame", "hit"])
        self.assertEqual(hits["frame"].tolist(), list(range(self.frames)))
        self.assertEqual(hits.loc[hits.hit > 0, "hit"].tolist(), [1, 2])
        reconstructed = pd.read_csv(self.match / "ball_trajectory_3d" / f"{self.stem}_3d.csv")
        self.assertEqual(list(reconstructed.columns), ["frame", "ball_x", "ball_y", "ball_z"])
        self.assertEqual(len(reconstructed), int(hits.loc[hits.hit > 0, "frame"].max()))
        self.assertTrue(np.isfinite(reconstructed.to_numpy()).all())

    def test_bundled_checkpoint_runs_through_hit_stage(self):
        pipeline.main([str(self.match), "--stage", "hit"])
        hits = pd.read_csv(self.match / "shot" / f"{self.stem}_hit_predict.csv")
        self.assertEqual(list(hits.columns), ["frame", "hit"])
        self.assertEqual(hits["frame"].tolist(), list(range(self.frames)))
        self.assertTrue(hits["hit"].isin([0, 1, 2]).all())

    def test_short_labeled_rally_keeps_separate_output_and_skips_reconstruction(self):
        self.shuttle.iloc[:11].to_csv(self.match / "ball_trajectory" / f"{self.stem}_ball.csv", index=False)
        with patch.object(pipeline, "load_hitnet") as load:
            pipeline.main([str(self.match), "--ground-truth"])
            load.return_value.predict.assert_not_called()
        output = self.match / "shot" / f"{self.stem}_hit_predict_bootstraped.csv"
        self.assertEqual(pd.read_csv(output)["hit"].tolist(), [0] * 11)
        self.assertFalse((self.match / "ball_trajectory_3d_bootstraped").exists())

    def test_single_video_reuses_player_poses_and_runs_all_remaining_stages(self):
        source = self.match.parent / self.video_path.name
        self.video_path.rename(source)
        stages = Mock()
        names = (
            "run_court_detection_on_match",
            "run_pose_detection_on_match",
            "run_pose_postprocessing",
            "run_shuttle_detection",
            "run_hit_detection",
            "run_3d_trajectory_reconstruction",
        )
        with patch.object(pipeline, "SHUTTLE_TRACKING_MODEL", self.court_path), patch.multiple(
            pipeline, **{name: getattr(stages, name) for name in names}
        ):
            pipeline.main([str(self.match), "--video", str(source)])
        self.assertTrue(self.video_path.is_symlink())
        self.assertTrue(self.video_path.samefile(source))
        self.assertEqual(
            [call[0] for call in stages.mock_calls],
            [names[i] for i in (0, 3, 4, 5)],
        )
        pipeline._link_single_rally(self.match, source)  # safe to rerun
        other = self.match.parent / "other.mp4"
        other.touch()
        with self.assertRaisesRegex(ValueError, "different rally"):
            pipeline._link_single_rally(self.match, other)

    def test_pose_stage_calls_external_python_and_publishes_only_completed_output(self):
        pose_python = Path("/some pose env/bin/python")
        raw_pose = self.match / "poses" / f"{self.stem}.out"
        temp_pose = raw_pose.with_suffix(".out.tmp")

        def fake_run(command, *, check):
            self.assertTrue(check)
            self.assertEqual(command[0], str(pose_python))
            self.assertEqual(command[1], str(pipeline.REPO_ROOT / "mmpose" / "run_mmpose.py"))
            self.assertEqual(command[command.index("--video-path") + 1], str(self.video_path))
            self.assertEqual(command[command.index("--out-file") + 1], str(temp_pose))
            temp_pose.write_text("frame 0\n")

        with (
            patch.object(pipeline, "assert_file_exists"),
            patch.object(pipeline.subprocess, "run", side_effect=fake_run) as launch,
        ):
            pipeline.main([str(self.match), "--stage", "pose", "--pose-python", str(pose_python)])
            pipeline.main([str(self.match), "--stage", "pose", "--pose-python", str(pose_python)])
            launch.assert_called_once()
        self.assertEqual(raw_pose.read_text(), "frame 0\n")
        self.assertFalse(temp_pose.exists())
