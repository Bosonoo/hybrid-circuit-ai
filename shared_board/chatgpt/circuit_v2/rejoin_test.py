"""Unmodified pause examiner, allowing the one added saved state type."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from mature import Live
from pane_field import Focus
from rejoin import Stitch
import mid_test
from sustain import Return
import pause_test


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("pause","return","cut","join"),required=True)
    p.add_argument("--previous")
    p.add_argument("--device",default="cuda")
    p.add_argument("--split",choices=tuple(pause_test.world.SPLITS),default="dev")
    from contact_time import Timed
    from width import Loaded
    with torch.serialization.safe_globals([Live,Return,Stitch,Focus,Timed,Loaded]):
        args=p.parse_args()
        examiner=mid_test if args.task in ("cut","join") else pause_test
        examiner.run(args)
