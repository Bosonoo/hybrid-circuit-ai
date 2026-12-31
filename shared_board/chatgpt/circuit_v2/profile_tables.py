"""Use the FOURCORNERS table program on separate profile results."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourcorners_tables as old
import factortable_layout as layout


def build():
    def glob(match):
        return layout.FILES.glob(match.replace("factortable_sameorder_","factortable_orderprofile_"))
    def load(label):
        return layout.load(label.replace("sameorder_","orderprofile_"))
    assert old.io is layout
    try:
        old.io=SimpleNamespace(load=load,GAP=layout.GAP,FILES=SimpleNamespace(glob=glob))
        out=old.build()
        assert "vorder" in out and "vpartial" in out
        return out
    finally:
        old.io=layout


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("use isolated Python with assertions enabled")
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--check",type=Path)
    par.add_argument("--json",action="store_true")
    args=par.parse_args()
    blocks=build()
    if args.check:
        print("Checked",old.check(blocks,json.loads(args.check.read_bytes())),
              "source blocks",file=sys.stderr)
    if args.json:
        print(json.dumps(blocks,sort_keys=True))
    else:
        for k,rows in blocks.items():
            print(k,len(rows),"rows")
            if k not in ("vchoices","vpattern","vexact"):
                for line in rows:
                    print(*line)
