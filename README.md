# Simple Neural Network on CHPC

A tiny PyTorch neural network, plus a SLURM script to run it on a CHPC GPU.

## What's in here

| File | What it does |
|---|---|
| `train.py` | Builds fake 2D data ("two moons"), trains a small neural network, prints accuracy, saves `model.pt`. |
| `job.slurm` | Tells CHPC's scheduler (SLURM) to give you 1 GPU and run `train.py`. |
| `.gitignore` | Keeps logs and `model.pt` out of git. |

## What the neural network does

Each data point is an `(x, y)` position. The points form two curved "moons", and
the network must learn which moon a point belongs to.

```
input (x, y)  ->  16 neurons  ->  16 neurons  ->  1 output (which moon?)
```

Training repeats 4 steps 200 times:

1. **Predict** - run the points through the network.
2. **Measure the error** - the loss says how wrong the predictions are.
3. **Compute gradients** - work out which way to nudge each weight (`loss.backward()`).
4. **Update the weights** - take a small step in that direction (`optimizer.step()`).

A healthy run shows the loss going down and accuracy going up (about 99% at the end).
No dataset is downloaded - the data is generated inside `train.py`.

## Run it on CHPC

Log in to CHPC, then:

```bash
git clone <your-repo-url> simple-nn
cd simple-nn
sbatch job.slurm
```

`sbatch` prints a job number, e.g. `Submitted batch job 1234567`. Then:

```bash
squeue --me                       # is it waiting (PD) or running (R)?
cat simple-nn_1234567.out         # the output (use your job number)
```

The output file will show the GPU name, the training progress, and the final
test accuracy. When the job is finished it also leaves `model.pt` (the trained weights).

## What the `#SBATCH` lines mean

| Line | Meaning |
|---|---|
| `--account=dbrown` | Which allocation the job is charged to |
| `--partition=soc-gpu-class-grn` | Which set of nodes to run on |
| `--qos=soc-gpu-students-grn` | The queue rules / priority |
| `--gres=gpu:1` | Request 1 GPU |
| `--cpus-per-task=2`, `--mem=8G` | 2 CPU cores and 8 GB RAM (plenty for this) |
| `--time=00:10:00` | Maximum run time - the job is killed after 10 minutes |
| `--output=%x_%j.out` | Log file name: `<job-name>_<job-id>.out` |

## If something goes wrong

- **`module load deeplearning/2025.4` fails** - that version may have been replaced.
  Run `module spider deeplearning`, then put a version it lists into `job.slurm`.
- **Job sits in `PD` (pending)** - the GPUs are busy; `squeue --me` shows the reason.
- **Want to check it's using the GPU** - the log should say `Using device: cuda`.

## Try it on your own computer (no GPU needed)

```bash
pip install torch
python train.py
```

It automatically uses the CPU if no GPU is found.
