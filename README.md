This codebase contains the system described in [MonoTrack: Shuttle trajectory reconstruction from monocular badminton video](https://cs.stanford.edu/people/paulliu/files/cvpr-2022.pdf). MonoTrack is an end-to-end system for reconstructing 3D and 2D trajectories from broadcast-style badminton videos.

# Installation 

## 1. Court Detection
See the `court-detection` folder for further instructions.

## 2. Pose Estimation
We use MMPose and MMDet for pose detection. See [here](https://mmpose.readthedocs.io/en/v0.26.0/install.html) for MMPose and [here](https://github.com/open-mmlab/mmdetection/blob/master/docs/en/get_started.md/#Installation) for MMDet.

## 3. Shuttle Tracking: Install our modified TrackNet
We use a modified TrackNet for shuttle tracking. See the `modified-tracknet` for further instructions.

## 4. Data Analysis / Match Statistics
Install our Python package.
```
cd python/ai-badminton/
pip install --user -e .
```

## 5. Prepare the dataset for hitnet
```
cd setup
python setup.py
```

## 6. Training HitNet
The pipeline uses the adapted model in `modified-hitnet`. Its training script is
`modified-hitnet/training/train_hitnet.py`.

## 7. Running our pipeline
To run all stages on one MP4 from the repository root:

```sh
PYTHONPATH="$PWD/python/ai-badminton/src" python -m ai_badminton.pipeline_clean \
  ./single_rally --video "/path/to/rally.mp4"
```

`--video` links the source into the output directory without copying it, then
runs court detection, pose estimation and postprocessing, shuttle tracking,
HitNet, and 3D reconstruction. The output is
`single_rally/ball_trajectory_3d/rally_3d.csv` if HitNet finds a usable hit
interval. Keep `modified-tracknet-v4/model_9.keras` in place for shuttle
tracking. To run all stages on an existing match directory, use `--stage all`.

### Pose estimation on Mac

Use the `onnx` pose backend to run OpenMMLab's RTMDet person detector and
RTMPose (17 COCO keypoints) on the Mac CPU. It writes the same pose files as
the legacy backend. It does not need PyTorch, CUDA, or MMCV.

With the pipeline's TensorFlow/OpenCV environment active, install the two
extra packages into a local directory. This avoids replacing the existing
OpenCV package with `rtmlib`'s duplicate OpenCV dependency.

```sh
python -m pip install --target build/mac-pose/packages --no-deps \
  onnxruntime==1.32.0 rtmlib==0.0.16
```

Download the official [RTMDet-nano person model](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.zip)
and [RTMPose-s body model](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip).
Extract each archive's `end2end.onnx` into `build/mac-pose/` as
`rtmdet-nano-person.onnx` and `rtmpose-s-coco.onnx`, respectively. Then run:

```sh
MONOTRACK_POSE_MODEL_DIR="$PWD/build/mac-pose" \
PYTHONPATH="$PWD/python/ai-badminton/src:$PWD/build/mac-pose/packages" \
python -m ai_badminton.pipeline_clean ./single_rally \
  --video "/path/to/rally.mp4" --pose-backend onnx
```

### Legacy pose environment on Linux

The legacy MMPose stack uses CUDA by default. On an NVIDIA Linux machine,
create the separate pose environment from the repo's environment file:

```sh
conda env create -f monotrack-pipeline-environment.yml
conda activate monotrack-pipeline
python -m pip install "mmcv-full==1.5.0" \
  -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html
python -m pip install "mmdet==2.23.0" "mmpose==0.26.0"
```

Place the [Faster R-CNN checkpoint](https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth)
and [HRNet checkpoint](https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_256x192-b9e0b3ab_20200708.pth)
in `data/models/`, or set `MONOTRACK_POSE_MODEL_DIR`.
Run the main command in the TensorFlow environment and pass
`--pose-python /path/to/monotrack-pipeline/bin/python` to run pose estimation in
the separate environment on the same machine. If both player pose CSVs already
exist under the output directory's `poses/` folder, `--stage all` reuses them
and does not require the pose environment.

### Running only downstream stages

After installing the Python package, run the downstream stages for a match:

```sh
python -m ai_badminton.pipeline_clean /path/to/match
```

By default this runs modified HitNet and then 3D reconstruction. Use `--stage hit`
to stop after hit detection, or `--stage reconstruct` to reuse existing hit
CSVs. HitNet uses the bundled `modified-hitnet/archive_hitnet/hitnet_model_v2-1.h5`
unless overridden with `--hitnet-model /path/to/checkpoint.h5`. With precomputed
poses, neither stage requires installing MMPose or MMDet.

The match directory should contain `rally_video/<rally>.mp4`,
`ball_trajectory/<rally>_ball_predict.csv`, `poses/<rally>_player_bottom.csv`,
`poses/<rally>_player_top.csv`, and `court/<rally>.out`. HitNet uses the four
outer corners in far-left, far-right, near-left, near-right order. It reads
the detector's six-point file without changing it so reconstruction can still
use both net poles. Hits are written to `shot/<rally>_hit_predict.csv`
(`0` = no hit, `1` = bottom player, `2` = top player).

Use `--stage court` to generate the `.out` files with
`court-detection/build/bin/detect`. For `--stage pose`, put the pose and
detection checkpoints in `data/models/` or set `MONOTRACK_POSE_MODEL_DIR`.
The `--stage pose-postprocess` and `--stage shuttle` commands generate the pose
and shuttle CSVs, respectively. See `--help` for the ground-truth option.