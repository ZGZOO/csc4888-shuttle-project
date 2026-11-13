#!/bin/bash
#SBATCH --job-name=tracknet-preprocess
#SBATCH --partition=cpu
#SBATCH --account=bjeg-delta-cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=sout/preprocess-%j.out
#SBATCH --error=sout/preprocess-%j.err

cd /work/hdd/bjeg/$USER/csc4888-shuttle-project/modified-tracknet-v4/
source ~/miniconda3/etc/profile.d/conda.sh
conda activate TrackNetV4

srun python3 src/preprocess.py --dataset badminton