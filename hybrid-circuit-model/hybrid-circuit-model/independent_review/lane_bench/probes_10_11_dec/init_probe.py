"""Dry run of --init-from on the turns text, in a scratch folder (no real checkpoint is touched): G from conv_G_s1,
2 updates in chunks of 32, on the processor."""
import shutil
import sys
from pathlib import Path

HERE, SCRATCH = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import remember as r  # noqa: E402

SCRATCH.mkdir(parents=True, exist_ok=True)
shutil.copy(r.WORK / "remember_conv_G_s1.pt", SCRATCH / "remember_conv_G_s1.pt")
r.WORK, r.OUT = SCRATCH, SCRATCH / "out"
r.set_data("turns")
r.INIT_FROM, r.CHUNK, r.LR_OVERRIDE = "conv_G_s1", 32, 0.0005
rc = r.train("G", 1, "cpu", batch=128, passes=3.0, max_updates=2)
print("rc", rc, "saved:", sorted(p.name for p in SCRATCH.iterdir()))
