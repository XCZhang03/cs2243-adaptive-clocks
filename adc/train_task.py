"""Train the per-cell-noise diffusion prior for a task.
Usage: python -m adc.train_task <task> <steps> <batch> [out_prefix]
env: ADC_INIT=<ckpt> fine-tunes from a checkpoint; ADC_LR sets the peak learning rate."""
import importlib
import os
import json
import sys
from .core import train

task = importlib.import_module(f"adc.tasks.{sys.argv[1]}")
steps, batch = int(sys.argv[2]), int(sys.argv[3])
prefix = sys.argv[4] if len(sys.argv) > 4 else "denoiser"
hist = train(task, steps, batch, prefix, lr=float(os.environ.get("ADC_LR", 3e-4)), init=os.environ.get("ADC_INIT"), log=lambda r: print(json.dumps(r) if isinstance(r, dict) else r, flush=True))
json.dump(hist, open(f"{prefix}_trainlog.json", "w"), indent=1)
