"""TIDEWAY. Check all original decisions in reverse and retain stopped partitions."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tideway_slope import run,parse


if __name__=="__main__":
    cfg=parse(__doc__)
    cfg.reverse=True
    run(cfg,mirror=True)
