#!/bin/bash
# ---------------------------------------------------------------------------
# SLURM job script: runs train.py on one GPU on CHPC.
# Submit it with:   sbatch job.slurm
# Lines starting with "#SBATCH" are instructions to SLURM, not comments.
# ---------------------------------------------------------------------------

#SBATCH --job-name=simple-nn            # name shown in the queue (squeue)
#SBATCH --account=dbrown                # which allocation is billed
#SBATCH --partition=soc-gpu-class-grn   # which group of nodes to run on
#SBATCH --qos=soc-gpu-students-grn      # the queue rules / priority level
#SBATCH --gres=gpu:1                    # ask for 1 GPU (any type)
#SBATCH --nodes=1                       # 1 machine
#SBATCH --ntasks=1                      # 1 process
#SBATCH --cpus-per-task=2               # 2 CPU cores for that process
#SBATCH --mem=8G                        # 8 GB of RAM
#SBATCH --time=00:10:00                 # max run time (hh:mm:ss); job is killed after this
#SBATCH --output=%x_%j.out              # log file: <job-name>_<job-id>.out

# Print some info so the log shows where/how the job ran.
echo "Job $SLURM_JOB_ID running on $(hostname)"
echo "Started at $(date)"
echo

# Load CHPC's ready-made PyTorch (with GPU support). No conda install needed.
# If this version doesn't exist any more, run:  module spider deeplearning
module load deeplearning/2025.4

# Show that the GPU is visible to the job.
nvidia-smi
echo

# Run the training script (from the folder where you ran `sbatch`).
python train.py

echo
echo "Finished at $(date)"
