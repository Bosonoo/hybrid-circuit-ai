"""WAKEWIRE. Check explicit rankings and independently optimize the stopping rule."""
from pathlib import Path
import argparse
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import table
from wakewire_opt import online_rows,calendar_rows


def main(opts):
    start=time.monotonic()
    h=calendar_rows(12,opts.reverse)
    table("wake_rules",h,opts.write)
    print(sum(t["calendars"] for t in h),"calendar tests",flush=True)
    a,b=online_rows(opts.reverse)
    table("wake_online",a,opts.write)
    table("wake_policies",b,opts.write)
    print(sum(t["strings"]for t in a),"flag strings",
          round(time.monotonic()-start,3),flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    main(parser.parse_args())
