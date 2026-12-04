#!/bin/bash
#SBATCH --job-name=tracknet-train-cont
#SBATCH --partition=gpuA100x4
#SBATCH --account=bjeg-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpu-bind=closest
#SBATCH --constraint=work
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --output=sout/train-%j.out
#SBATCH --error=sout/train-%j.err

cd /work/hdd/bjeg/$USER/csc4888-shuttle-project/modified-tracknet-v4/
source ~/miniconda3/etc/profile.d/conda.sh
conda activate TrackNetV4

srun python3 src/train.py --model_name Baseline_TrackNetV2 --dataset badminton --model_path ./models/20261115_030721/model_2.keras --epochs 28