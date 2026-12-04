from ai_badminton.pose import process_pose_file, read_player_poses
from ai_badminton.court import Court, read_court, court_points_to_corners, court_points_to_corners_and_poles
from ai_badminton.hit_detector import MLHitDetector
from ai_badminton.trajectory import Trajectory
from ai_badminton.rally_reconstructor import Court3D, RallyReconstructor

from mmpose.apis import (inference_top_down_pose_model, init_pose_model,
                         process_mmdet_results, vis_pose_result)

try:
    from mmdet.apis import inference_detector, init_detector
    has_mmdet = True
except (ImportError, ModuleNotFoundError):
    has_mmdet = False

assert has_mmdet, 'Please install mmdet to run the demo.'

from tqdm import tqdm
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, array_to_img
import pandas as pd

import numpy as np

from pathlib import Path
import subprocess
import sys
import time
import copy

# TrackNetV4 lives in this repo. Its src directory is the import root used by eval.py.
REPO_ROOT = Path(__file__).resolve().parents[4]
TRACKNET_V4_SRC = REPO_ROOT / "modified-tracknet-v4" / "src"
sys.path.insert(0, str(TRACKNET_V4_SRC))
from util import custom_loss
from models.TrackNetV4 import MotionPromptLayer, FusionLayerTypeA, FusionLayerTypeB
from constants import HEIGHT, WIDTH

# TrackNetV4 predicts three frames at a time.
NUM_CONSEC = 3

####################################################################################################

MODEL_PATH = "/home/juiwang/ai-badminton/data/models"
CODE_BASE_PATH = "/home/juiwang/ai-badminton/code/ai-badminton"

DET_CONFIG = f"{CODE_BASE_PATH}/mmpose/configs/faster_rcnn_r50_fpn_coco.py"
POSE_CONFIG = f"{CODE_BASE_PATH}/mmpose/configs/2d_kpt_sview_rgb_img/topdown_heatmap/coco/hrnet_w48_coco_256x192.py"
DET_CHECKPOINT = f"{MODEL_PATH}/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"
POSE_CHECKPOINT = f"{MODEL_PATH}/hrnet_w48_coco_256x192-b9e0b3ab_20200708.pth"

# Weights file added at the TrackNetV4 project root.
SHUTTLE_TRACKING_MODEL = REPO_ROOT / "modified-tracknet-v4" / "model_9.keras"
HIT_DETECTION_MODEL = f"{MODEL_PATH}/hitnet_conv_model_predict_direction-12-6-0.h5"

COURT_DETECTION_BIN = f"{CODE_BASE_PATH}/tennis-court-detection/build/bin/detect"

# optional
DEVICE="cuda:0"
DET_CAT_ID=1
BBOX_THR=0.3

# global
u_det_model = None
u_pose_model = None

def assert_file_exists(file_path):
    p = Path(file_path)
    assert p.is_file()

def run(cmd):
    print(cmd)
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError:
        raise Exception("cmd process returned error code")

def run_mmpose(video_path, output_file, det_model, pose_model):

    dataset = pose_model.cfg.data['test']['type']

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), f'Faild to load video file {video_path}'

    out_file = open(output_file, 'w')

    # optional
    return_heatmap = False

    # e.g. use ('backbone', ) to return backbone feature
    output_layer_names = None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_id in tqdm(range(total_frames)):
        out_file.write('frame %d\n' % frame_id)
        flag, img = cap.read()
        if not flag:
            break
        # test a single image, the resulting box is (x1, y1, x2, y2)
        mmdet_results = inference_detector(det_model, img)

        # keep the person class bounding boxes.
        person_results = process_mmdet_results(mmdet_results, DET_CAT_ID)

        # test a single image, with a list of bboxes.
        pose_results, returned_outputs = inference_top_down_pose_model(
            pose_model,
            img,
            person_results,
            bbox_thr=BBOX_THR,
            format='xyxy',
            dataset=dataset,
            return_heatmap=return_heatmap,
            outputs=output_layer_names)

        for i, result in enumerate(pose_results):
            out_file.write('pose %d\n' % i)
            for kp in range(result['keypoints'].shape[0]):
                keypoints = " ".join(str(x) for x in result['keypoints'][kp])
                out_file.write(keypoints + '\n')

def run_pose_detection_on_match(match_dir):

    assert_file_exists(DET_CONFIG)
    assert_file_exists(DET_CHECKPOINT)
    assert_file_exists(POSE_CONFIG)
    assert_file_exists(POSE_CHECKPOINT)

    # build the detector and pose model from a config file and a checkpoint file
    det_model = init_detector(DET_CONFIG, DET_CHECKPOINT, device=DEVICE.lower())
    pose_model = init_pose_model(POSE_CONFIG, POSE_CHECKPOINT, device=DEVICE.lower())

    pose_output = match_dir / "poses"
    pose_output.mkdir(parents=True, exist_ok=True)

    rally_dir = match_dir / "rally_video"
    assert rally_dir.is_dir()

    for video_path in rally_dir.iterdir():
        print("\n", video_path)
        output_file = pose_output / (video_path.stem + ".out")
        if output_file.is_file():
            continue

        run_mmpose(video_path, str(output_file), det_model, pose_model)

def run_pose_postprocessing(match_dir):

    court_path = match_dir / "court"
    assert court_path.is_dir(), f"Court path {str(court_path)} does not exist."
    for p in court_path.iterdir():
        if p.suffix == ".out":
            print(f"Reading court file: {str(p)}")
            court_pts = read_court(str(p))
            corners = [court_pts[1], court_pts[2], court_pts[0], court_pts[3]]
            court = Court(corners)

            pose_path = match_dir / "poses" / (p.stem + ".out")
            assert pose_path.is_file(), f"Pose path {str(pose_path)} does not exist["

            output_prefix = pose_path.with_suffix("")

            print(f"Processing pose file {str(pose_path)} with output prefix {str(output_prefix)}")
            process_pose_file(str(pose_path),
                              str(output_prefix),
                              court,
                              True)

def run_court_detection_on_match(match_dir):

    assert_file_exists(COURT_DETECTION_BIN)

    court_output = match_dir / "court"
    court_output.mkdir(parents=True, exist_ok=True)

    rally_dir = match_dir / "rally_video"
    assert rally_dir.is_dir()

    for video_path in rally_dir.iterdir():
        print("\n", video_path)
        output_file = court_output / (video_path.stem + ".out")
        output_file.parent.mkdir(parents=True, exist_ok=True)
        if output_file.is_file():
            continue

        cmd = f"{COURT_DETECTION_BIN} {str(video_path)} {str(output_file)}"
        try:
            run(cmd)
        except Exception:
            print(f"ERROR on computing court for {str(video_path)} in {str(match_dir)}")

_tracknet_model = None
_tracknet_model_path = None

def _format_timestamp(milliseconds):
    """Same clock string the previous TrackNet writer stored in the Time column."""
    remain = int(milliseconds / 1000)
    seconds = (remain % 60) + ((milliseconds / 1000) - remain)
    remain = int(remain / 60)
    minutes = remain % 60
    hours = int(remain / 60)
    second_text = str(seconds)
    if len(str(int(seconds))) == 1:
        second_text = "0" + second_text
    return f"{hours:02d}:{minutes:02d}:{second_text}"

class _CpuTrackNet:
    """The saved TrackNet graph is channels-first. This Mac's TensorFlow only convolves channels-last, so each convolution, pool, and upsample is transposed for the CPU and transposed back. Batch-norm still normalizes width, which is what model_9.keras was trained with."""

    def __init__(self, keras_model):
        self._weights = {
            layer.name: [tf.constant(value) for value in layer.get_weights()]
            for layer in keras_model.layers
            if layer.get_weights()
        }

    def _conv(self, x, name):
        kernel, bias = self._weights[name]
        return tf.nn.bias_add(tf.nn.conv2d(x, kernel, strides=1, padding="SAME"), bias)

    def _normalize_width(self, x, name):
        gamma, beta, mean, variance = [tf.reshape(value, (1, 1, -1, 1)) for value in self._weights[name]]
        return (x - mean) / tf.sqrt(variance + 0.001) * gamma + beta

    def _block(self, x, conv_name, norm_name):
        return self._normalize_width(tf.nn.relu(self._conv(x, conv_name)), norm_name)

    def _forward(self, x):
        x = self._block(x, "conv2d", "batch_normalization")
        skip_64 = self._block(x, "conv2d_1", "batch_normalization_1")
        x = tf.nn.max_pool2d(skip_64, ksize=2, strides=2, padding="VALID")
        x = self._block(x, "conv2d_2", "batch_normalization_2")
        skip_128 = self._block(x, "conv2d_3", "batch_normalization_3")
        x = tf.nn.max_pool2d(skip_128, ksize=2, strides=2, padding="VALID")
        x = self._block(x, "conv2d_4", "batch_normalization_4")
        x = self._block(x, "conv2d_5", "batch_normalization_5")
        skip_256 = self._block(x, "conv2d_6", "batch_normalization_6")
        x = tf.nn.max_pool2d(skip_256, ksize=2, strides=2, padding="VALID")
        x = self._block(x, "conv2d_7", "batch_normalization_7")
        x = self._block(x, "conv2d_8", "batch_normalization_8")
        x = self._block(x, "conv2d_9", "batch_normalization_9")
        x = tf.concat([self._upsample(x), skip_256], axis=-1)
        x = self._block(x, "conv2d_10", "batch_normalization_10")
        x = self._block(x, "conv2d_11", "batch_normalization_11")
        x = self._block(x, "conv2d_12", "batch_normalization_12")
        x = tf.concat([self._upsample(x), skip_128], axis=-1)
        x = self._block(x, "conv2d_13", "batch_normalization_13")
        x = self._block(x, "conv2d_14", "batch_normalization_14")
        x = tf.concat([self._upsample(x), skip_64], axis=-1)
        x = self._block(x, "conv2d_15", "batch_normalization_15")
        x = self._block(x, "conv2d_16", "batch_normalization_16")
        return tf.nn.sigmoid(self._conv(x, "conv2d_17"))

    @staticmethod
    def _upsample(x):
        return tf.repeat(tf.repeat(x, 2, axis=1), 2, axis=2)

    def predict(self, batch, batch_size=1, verbose=0):
        del batch_size, verbose
        channels_last = tf.constant(np.transpose(batch, (0, 2, 3, 1)))
        heatmaps = self._forward(channels_last).numpy()
        return np.transpose(heatmaps, (0, 3, 1, 2))

def _load_tracknet(weights_path):
    global _tracknet_model, _tracknet_model_path
    weights_path = str(weights_path)
    if _tracknet_model is not None and _tracknet_model_path == weights_path:
        return _tracknet_model

    keras_model = load_model(
        weights_path,
        custom_objects={
            "custom_loss": custom_loss,
            "MotionPromptLayer": MotionPromptLayer,
            "FusionLayerTypeA": FusionLayerTypeA,
            "FusionLayerTypeB": FusionLayerTypeB,
        },
    )
    _tracknet_model = _CpuTrackNet(keras_model)
    _tracknet_model_path = weights_path
    return _tracknet_model

def _heatmap_center(binary_heatmap):
    if np.amax(binary_heatmap) <= 0:
        return None
    contours, _ = cv2.findContours(binary_heatmap.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = max((cv2.boundingRect(contour) for contour in contours), key=lambda box: box[2] * box[3])
    return x + w / 2.0, y + h / 2.0

def _tracknet_input(frames):
    """Match the badminton training tensors: BGR frames, resized, left on the 0–255 scale.

    BadmintonDataset writes those values straight into the .npy files, and eval.py loads them unchanged.
    """
    channels = []
    for frame in frames:
        resized = array_to_img(frame).resize((WIDTH, HEIGHT))
        channels.extend(np.moveaxis(img_to_array(resized), -1, 0)[:3])
    return np.asarray(channels).reshape((1, NUM_CONSEC * 3, HEIGHT, WIDTH)).astype("float32")

def tracknet_inference(video_path, weights_path, output_path):

    print("tracknet_v4_inference")
    model = _load_tracknet(weights_path)

    print("Beginning prediction")
    start = time.time()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    def read_frame():
        success, image = cap.read()
        timestamp = _format_timestamp(cap.get(cv2.CAP_PROP_POS_MSEC))
        return success, image, timestamp

    frames = []
    timestamps = []
    for _ in range(NUM_CONSEC):
        success, image, timestamp = read_frame()
        if not success:
            cap.release()
            raise RuntimeError(f"Video {video_path} has fewer than {NUM_CONSEC} frames")
        frames.append(image)
        timestamps.append(timestamp)

    height_ratio = frames[0].shape[0] / HEIGHT
    width_ratio = frames[0].shape[1] / WIDTH
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total)
    count = 0

    with open(output_path, "w") as stream:
        stream.write("Frame,Visibility,X,Y,Time\n")
        while True:
            predictions = model.predict(_tracknet_input(frames), batch_size=1, verbose=0)[0]
            heatmaps = ((predictions > 0.5).astype("float32") * 255).astype("uint8")
            for i in range(NUM_CONSEC):
                center = _heatmap_center(heatmaps[i])
                if center is None:
                    stream.write(f"{count},0,0,0,{timestamps[i]}\n")
                else:
                    x, y = center
                    stream.write(f"{count},1,{int(x * width_ratio)},{int(y * height_ratio)},{timestamps[i]}\n")
                count += 1

            frames = []
            timestamps = []
            reached_end = False
            for _ in range(NUM_CONSEC):
                success, image, timestamp = read_frame()
                if not success:
                    reached_end = True
                    break
                frames.append(image)
                timestamps.append(timestamp)
            if reached_end:
                break

            pbar.n = count
            pbar.last_print_n = count
            pbar.refresh()

    pbar.close()
    cap.release()
    print("Prediction time:", time.time() - start, "secs")
    print("Done......")

def run_shuttle_detection(match_dir):

    assert SHUTTLE_TRACKING_MODEL.is_file(), f"TrackNetV4 weights not found: {SHUTTLE_TRACKING_MODEL}"

    shuttle_output = match_dir / "ball_trajectory"
    shuttle_output.mkdir(parents=True, exist_ok=True)

    rally_dir = match_dir / "rally_video"
    assert rally_dir.is_dir()

    for video_path in rally_dir.iterdir():
        if video_path.suffix != ".mp4":
            continue

        output_path = shuttle_output / (video_path.stem + "_ball_predict.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tracknet_inference(video_path, SHUTTLE_TRACKING_MODEL, output_path)

def read_poses_court_trajectory(match_path, video_name, read_predicted_trajectory=True):
    poses = read_player_poses(str(match_path / "poses" / video_name))

    court_pts = read_court(str(match_path / "court" / (video_name + ".out")))
    court_corners, pole_tips = court_points_to_corners_and_poles(court_pts)
    court = Court(corners = court_corners)
    court3d = Court3D(court_corners, pole_tips)

    if read_predicted_trajectory:
        trajectory_path = match_path / "ball_trajectory" / (str(video_name) + "_ball_predict.csv")
    else:
        trajectory_path = match_path / "ball_trajectory" / (str(video_name) + "_ball.csv")
    assert trajectory_path.is_file()
    trajectory = Trajectory(str(trajectory_path), interp=True)

    return {
        "poses": poses,
        "court": court,
        "court3d": court3d,
        "trajectory2d": trajectory
    }

def run_hit_detection_inference(video_path, trajectory, poses, court, hit_detection_model,
                                output_path):

    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened(), "Error opening video stream or file"

    fps = cap.get(cv2.CAP_PROP_FPS)
    detector = MLHitDetector(
        court,
        poses,
        trajectory,
        hit_detection_model,
        fps=fps
    )
    result, is_hit = detector.detect_hits()
    print("result = \n", result, len(result))
    print("is_hit = \n", is_hit, len(is_hit))

    # Write hit to csv file
    L = len(trajectory.X)
    frames = list(range(L))
    hits = [0] * L
    for fid, pid in zip(result, is_hit):
        hits[fid] = pid

    data = {'frame' : frames, 'hit' : hits}
    df = pd.DataFrame(data=data)
    print(df)
    df.to_csv(str(output_path), index=False)

def run_hit_detection(match_path, use_predicted_hits_trajectory=True):

    assert Path(HIT_DETECTION_MODEL).is_file()

    hit_output = match_path / "shot"
    hit_output.mkdir(parents=True, exist_ok=True)

    rally_dir = match_path / "rally_video"
    assert rally_dir.is_dir()

    for video_path in rally_dir.iterdir():
        if video_path.suffix != ".mp4":
            continue

        video_name = video_path.stem

        print(f"Processing video for hit detection: {video_name}")

        metadata = read_poses_court_trajectory(match_path, video_name, use_predicted_hits_trajectory)

        if use_predicted_hits_trajectory:
            output_path = hit_output / (video_path.stem + "_hit_predict.csv")
        else:
            output_path = hit_output / (video_path.stem + "_hit_predict_bootstraped.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        run_hit_detection_inference(video_path,
                                    metadata["trajectory2d"],
                                    metadata["poses"],
                                    metadata["court"],
                                    HIT_DETECTION_MODEL,
                                    output_path)

def run_3d_trajectory_reconstruction(match_path, use_predicted_hits_trajectory=True):

    def fix_gt_hits(hits_data, match_name, video_name):
        # 1 is bottom player, 2 is top player, alternate since this will be hand labeled hit frames
        ground_truth_start_hit_result = {
            ("test_match3", "1_02_00") : 2,
            ("test_match3", "1_03_02") : 1,
            ("test_match3", "1_05_02") : 2,
            ("test_match3", "1_05_03") : 2,
            ("test_match3", "1_06_05") : 2,
            ("test_match3", "1_06_06") : 2,
            ("test_match3", "1_08_08") : 2,
            ("test_match3", "1_08_09") : 2,
            #("test_match3", "1_09_12") : 1, # no gt hit
            ("test_match3", "1_09_15") : 1,
            ("test_match3", "1_10_16") : 2,
        }

        key = (match_name, video_name)
        if key in ground_truth_start_hit_result:
            new_hits_data = copy.copy(hits_data)
            start_hit_result = ground_truth_start_hit_result[key]
            count = 0
            for ii in range(new_hits_data.shape[0]):
                print(ii, new_hits_data.at[ii, "hit"])
                if new_hits_data.at[ii, "hit"] == 1:
                    count += 1
                    # if odd, use the result from start_hit_result
                    if count % 2 == 1:
                        new_hits_data.at[ii, "hit"] = start_hit_result
                    else:
                        new_hits_data.at[ii, "hit"] = (start_hit_result % 2) + 1
            return new_hits_data
        else:
            print("**WARNING** ground truth hits label not exist. Using TrackNet data. This results in no player info in hits (and thus trajectories all being on same side")
            return hits_data




    rally_dir = match_path / "rally_video"
    assert rally_dir.is_dir()

    for video_path in rally_dir.iterdir():
        if video_path.suffix != ".mp4":
            continue

        video_name = video_path.stem

        print(f"Processing video for 3d trajectory reconstruction: {video_name}")

        metadata = read_poses_court_trajectory(match_path, video_name, use_predicted_hits_trajectory)

        if use_predicted_hits_trajectory:
            hits_path = match_path / "shot" / (video_name + "_hit_predict.csv")
        else:
            hits_path = match_path / "shot" / (video_name + "_hit.csv")
        assert hits_path.is_file(), f"Hits file does not exist: {hits_path}"
        hits_data = pd.read_csv(str(hits_path))
        if not use_predicted_hits_trajectory:
            hits_data = fix_gt_hits(hits_data, match_path.stem, video_name)

        cap = cv2.VideoCapture(str(video_path))
        assert cap.isOpened(), f"Cannot open video: {video_path}"
        fps = cap.get(cv2.CAP_PROP_FPS)

        reconstructor = RallyReconstructor(
            metadata["court3d"],
            metadata["poses"],
            metadata["trajectory2d"],
            hits_data
        )
        reconstruct_first_shot = True
        results = reconstructor.reconstruct(fps, reconstruct_first_shot)

        # write results
        if use_predicted_hits_trajectory:
            output_path = match_path / "ball_trajectory_3d" / (video_name + "_3d.csv")
        else:
            output_path = match_path / "ball_trajectory_3d_bootstraped" / (video_name + "_3d.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        N_frames = min(len(metadata["trajectory2d"].X), results.shape[0])
        data = {
            'frame' : list(range(N_frames)),
            'ball_x' : results[:,0].tolist(),
            'ball_y' : results[:,1].tolist(),
            'ball_z' : results[:,2].tolist()
        }
        pd.DataFrame(data=data).to_csv(str(output_path), index=False)

if __name__ == "__main__":

    base_dir = Path("/sensei-fs/users/juiwang/ai-badminton/data/tracknetv2_042022/profession_dataset")

    # training data
    #for match_idx in range(1, 23):
    #    print(f"\n\nComputing ML data for match_{match_idx}")
#
    #    match_dir = base_dir / f"match{match_idx}"
#
    #    #print("=== Running pose detection ===")
    #    #run_pose_detection_on_match(match_dir)
#
    #    #print("=== Running court detection ===")
    #    #run_court_detection_on_match(match_dir)
#
    #    #print("=== Running pose postprocessing ===")
    #    #run_pose_postprocessing(match_dir)
#
    #    #print("=== Running shuttle detection ===")
    #    #run_shuttle_detection(match_dir)
#
    #    print("=== Running shot detection ===")
    #    run_hit_detection(match_dir, False)
#
    #    print("=== Running 3D reconstruction ===")
    #    run_3d_trajectory_reconstruction(match_dir, False)

    ### validation data
    for match_idx in range(1, 4):
        print(f"\n\nComputing ML data for test_match_{match_idx}")

        # FIXME debug START
        if match_idx != 3:
            continue
        # FIXME debug END

        match_dir = base_dir / f"test_match{match_idx}"

        #print("=== Running pose detection ===")
        #run_pose_detection_on_match(match_dir)

        #print("=== Running court detection ===")
        #run_court_detection_on_match(match_dir)

        #print("=== Running pose postprocessing ===")
        #run_pose_postprocessing(match_dir)

        #print("=== Running shuttle detection ===")
        #run_shuttle_detection(match_dir)

        #print("=== Running shot detection ===")
        #run_hit_detection(match_dir, False)

        print("=== Running 3D reconstruction ===")
        run_3d_trajectory_reconstruction(match_dir, False)

    # debugging
    #run_shuttle_detection(Path("/home/juiwang/ai-badminton/data/tracknetv2_042022/profession_dataset/match1_cp"))
    #run_hit_detection(Path("/home/juiwang/ai-badminton/data/tracknetv2_042022/profession_dataset/match1_cp"))
    #run_3d_trajectory_reconstruction(Path("/home/juiwang/ai-badminton/data/tracknetv2_042022/profession_dataset/match1"))

