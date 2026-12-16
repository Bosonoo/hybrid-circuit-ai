"""Compare the same four practice commands after calibrating the hand."""
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from reuse_live import system
from intent_calibration import trial, SALT, PROBES
from reuse_train import store, calibrate


if __name__=="__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:]:
        if name not in {f+s for f in "CG" for s in "123"}:
            raise ValueError("Unknown model")
        after=trial(name,True,system)
        record=dict(tag=name,lines=PROBES,salt=SALT,steps=54,amplitude=calibrate(name).item(),F=after)
        store(name+"_practice",record)
        print(name,round(max(after["final"]),4),after["ticks"],flush=True)
