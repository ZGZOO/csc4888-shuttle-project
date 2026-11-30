#!/bin/bash
#SBATCH --job-name=tracknet-eval
#SBATCH --partition=gpuA100x4
#SBATCH --account=bjeg-delta-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpu-bind=closest
#SBATCH --constraint=work
#SBATCH --mem=60G
#SBATCH --time=3:00:00
#SBATCH --output=sout/eval-%j.out
#SBATCH --error=sout/eval-%j.err

cd /work/hdd/bjeg/$USER/csc4888-shuttle-project/modified-tracknet-v4/
source ~/miniconda3/etc/profile.d/conda.sh
conda activate TrackNetV4

srun python3 src/eval.py --model_path ./models/20261116_041623/model_9.keras --dataset badminton --result_dir ./results