"""Adapt modified HitNet's event predictions to MonoTrack's match layout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from hitnet_infer import (
    aggregate_window_predictions,
    build_windows_from_arrays,
)
from eval_events import frames_to_events
from train_hitnet import (
    FEATURES_PER_FRAME,
    NUM_CONSEC,
    flatten_court_corners,
    read_ball_trajectory,
    read_court,
)

MODEL_PATH = Path(__file__).resolve().parents[1] / "archive_hitnet" / "hitnet_model_v2-1.h5"


def load_hitnet(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Modified HitNet checkpoint not found: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (NUM_CONSEC * FEATURES_PER_FRAME,) or model.output_shape[1:] != (3,):
        raise ValueError(f"{model_path}: expected a modified HitNet model with 936 inputs and 3 classes")
    return model


def hit_output_path(match_dir, stem, use_predicted_trajectory=True):
    suffix = "_hit_predict.csv" if use_predicted_trajectory else "_hit_predict_bootstraped.csv"
    return match_dir / "shot" / f"{stem}{suffix}"


def _read_monotrack_pose(path):
    # MonoTrack includes a frame column; HitNet needs just the 17 (x, y) pairs.
    pose = pd.read_csv(path).drop(columns="frame", errors="ignore")
    if pose.shape[1] != 34:
        raise ValueError(f"{path}: expected 34 pose coordinate columns")
    return pose.fillna(0).to_numpy(dtype=np.float64)


def predict_monotrack_rally(match_dir, stem, model, use_predicted_trajectory=True):
    """Write discrete hit events in the CSV consumed by 3D reconstruction."""
    ball_suffix = "_ball_predict.csv" if use_predicted_trajectory else "_ball.csv"
    ball_x, ball_y = read_ball_trajectory(match_dir / "ball_trajectory" / f"{stem}{ball_suffix}")
    bottom = _read_monotrack_pose(match_dir / "poses" / f"{stem}_player_bottom.csv")
    top = _read_monotrack_pose(match_dir / "poses" / f"{stem}_player_top.csv")
    corners = flatten_court_corners(read_court(match_dir / "court" / f"{stem}.out"))
    result = build_windows_from_arrays(ball_x, ball_y, bottom, top, corners)

    events = []
    if result is not None:
        windows, num_frames = result
        window_probs = model.predict(windows, verbose=0)
        frame_probs = aggregate_window_predictions(window_probs, num_frames)
        events = frames_to_events(frame_probs, merge_gap=2, min_run=1)

    # Retain one row per shuttle frame, even when poses end earlier.
    hits = np.zeros(len(ball_x), dtype=int)
    for frame, player in events:
        hits[frame] = player

    output_path = hit_output_path(match_dir, stem, use_predicted_trajectory)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": np.arange(len(hits)), "hit": hits}).to_csv(output_path, index=False)
    print(f"Wrote {output_path} ({len(events)} hit events)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_dir", type=Path, help="MonoTrack match directory")
    parser.add_argument("stem", help="Rally name without extension")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--ground-truth", action="store_true", help="Use the labeled shuttle trajectory")
    args = parser.parse_args()
    predict_monotrack_rally(args.match_dir, args.stem, load_hitnet(args.model), not args.ground_truth)


if __name__ == "__main__":
    main()