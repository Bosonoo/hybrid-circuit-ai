"""Dry run of turns12 for H in a scratch folder (no real checkpoint touched): from turns_H_s1, 2 updates of batch 16
in chunks of 8 on the processor; then the follow-up test machinery on 4 questions is not run (too slow on CPU)."""
import shutil
import sys
from pathlib import Path

import torch

HERE, SCRATCH = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import remember as r  # noqa: E402

torch.set_num_threads(3)
SCRATCH.mkdir(parents=True, exist_ok=True)
shutil.copy(r.WORK / "remember_turns_H_s1.pt", SCRATCH / "remember_turns_H_s1.pt")
r.WORK, r.OUT = SCRATCH, SCRATCH / "out"
r.set_data("turns12")
print("tag", r.TAG)
r.INIT_FROM, r.CHUNK, r.LR_OVERRIDE = "turns_H_s1", 8, 0.001
rc = r.train("H", 1, "cpu", batch=16, passes=0.02, max_updates=2)
ck = torch.load(SCRATCH / "remember_turns12_H_s1.pt", weights_only=False)
print("rc", rc, "config turns:", ck["config"]["turns"], "init_from:", ck["config"].get("init_from"))
