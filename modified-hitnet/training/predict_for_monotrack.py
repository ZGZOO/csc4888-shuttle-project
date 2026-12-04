from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from hitnet_infer import (
    build_inference_windows,
    aggregate_window_predictions,
)
from eval_events import frames_to_events


# Change these for your rally
MODEL_PATH = Path("../archive_hitnet/hitnet_model_v2.h5")
DATA_DIR = Path("/path/to/your/data")
RALLY_STEM = "29_set1_5"

# MonoTrack's downstream code expects this naming convention.
OUTPUT_PATH = Path(
    "/path/to/monotrack/match1/shot/29_set1_5_hit_predict.csv"
)


def main():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    # Load the rally's shuttle, pose, and court data and build
    # the 12-frame windows expected by the adapted model.
    result = build_inference_windows(RALLY_STEM, DATA_DIR)

    if result is None:
        raise RuntimeError("Could not build inference windows. Check the input files.")

    windows, num_frames = result

    # Predict three probabilities for each window:
    # [no hit, bottom hit, top hit].
    window_probs = model.predict(windows, verbose=0)

    # Combine overlapping windows into one probability vector per frame.
    frame_probs = aggregate_window_predictions(window_probs, num_frames)

    # Convert predicted runs into discrete (frame, player) events.
    events = frames_to_events(
        frame_probs,
        merge_gap=2,
        min_run=1,
    )

    # Create one row per frame, with a nonzero value only at event frames.
    hits = np.zeros(num_frames, dtype=int)

    for frame, player in events:
        hits[frame] = player

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "frame": np.arange(num_frames),
        "hit": hits,
    }).to_csv(OUTPUT_PATH, index=False)

    print(f"Wrote {OUTPUT_PATH}")
    print(f"Detected events: {events}")

    if not events:
        print("Warning: no hits detected; MonoTrack reconstruction expects at least one.")


if __name__ == "__main__":
    main()