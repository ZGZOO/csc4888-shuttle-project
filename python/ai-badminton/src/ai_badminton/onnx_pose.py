"""Run OpenMMLab's RTMDet and RTMPose exports without CUDA or MMCV."""

import cv2
import numpy as np
from tqdm import tqdm


def load_pose_models(model_dir):
    detector_path = model_dir / "rtmdet-nano-person.onnx"
    pose_path = model_dir / "rtmpose-s-coco.onnx"
    for path in (detector_path, pose_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing ONNX pose model: {path}. See the Mac pose setup in README.md.")
    try:
        import onnxruntime  # noqa: F401
        from rtmlib import RTMDet, RTMPose
    except ImportError as exc:
        raise RuntimeError("The ONNX pose backend needs onnxruntime and rtmlib; see README.md.") from exc

    detector = RTMDet(str(detector_path), model_input_size=(320, 320), device="cpu")
    pose = RTMPose(str(pose_path), model_input_size=(192, 256), device="cpu")
    return detector, pose


def run_onnx_pose(video_path, output_path, detector, estimator):
    """Write the same per-frame COCO keypoints as the legacy pose stage."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise OSError(f"Cannot open video for pose estimation: {video_path}")
        frame_id = 0
        with open(output_path, "w") as stream, tqdm(
            total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), desc="Estimating player poses"
        ) as progress:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                stream.write(f"frame {frame_id}\n")
                boxes = detector(image)  # RTMDet expects BGR.
                if len(boxes):
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    keypoints, scores = estimator(rgb, bboxes=boxes)
                    if keypoints.shape != (len(boxes), 17, 2) or scores.shape != (len(boxes), 17):
                        raise ValueError("Expected 17 COCO keypoints per detected person")
                    for player_id, (xy, confidence) in enumerate(zip(keypoints, scores)):
                        if not np.isfinite(xy).all() or not np.isfinite(confidence).all():
                            continue
                        stream.write(f"pose {player_id}\n")
                        for (x, y), score in zip(xy, confidence):
                            stream.write(f"{x:.4f} {y:.4f} {score:.6f}\n")
                frame_id += 1
                progress.update()
        if not frame_id:
            raise OSError(f"No decodable frames in {video_path}")
    finally:
        cap.release()
