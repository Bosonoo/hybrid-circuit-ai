"""Unmodified pause examiner, allowing the one added saved state type."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from mature import Live
from sustain import Return
import pause_test


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("pause","return"),required=True)
    p.add_argument("--previous")
    p.add_argument("--device",default="cuda")
    p.add_argument("--split",choices=tuple(pause_test.world.SPLITS),default="dev")
    with torch.serialization.safe_globals([Live,Return]):
        pause_test.run(p.parse_args())
