import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from ai_badminton.onnx_pose import run_onnx_pose


class OnnxPoseTest(unittest.TestCase):
    def test_write_coco_poses_and_keep_empty_frames(self):
        frame = np.array([[[1, 2, 3]]], dtype=np.uint8)
        cap = Mock()
        cap.get.return_value = 2
        cap.read.side_effect = [(True, frame), (True, frame), (False, None)]
        boxes = np.array([[0, 0, 1, 1]])
        detector = Mock(side_effect=[boxes, np.empty((0, 4))])
        estimator = Mock(return_value=(np.ones((1, 17, 2)), np.full((1, 17), 0.75)))
        with tempfile.TemporaryDirectory() as tmp, patch(
            "ai_badminton.onnx_pose.cv2.VideoCapture", return_value=cap
        ):
            output = Path(tmp) / "pose.out"
            run_onnx_pose("rally.mp4", output, detector, estimator)
            self.assertEqual(
                output.read_text().splitlines(),
                ["frame 0", "pose 0"] + ["1.0000 1.0000 0.750000"] * 17 + ["frame 1"],
            )
        np.testing.assert_array_equal(detector.call_args.args[0], [[[1, 2, 3]]])
        estimator.assert_called_once()
        np.testing.assert_array_equal(estimator.call_args.args[0], [[[3, 2, 1]]])
        self.assertIs(estimator.call_args.kwargs["bboxes"], boxes)
        cap.release.assert_called_once()
