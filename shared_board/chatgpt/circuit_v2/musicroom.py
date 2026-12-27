"""Run the LOOMROOM offline simulator with one verified MUSICDESK package.

The simulated keys and surface are the same. One backend choice at launch,
no selection by message content, no real devices and no saved conversations.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loomroom as room
import musicdesk_run as bench
from musicdesk_run import torch,PLAN


def main():
    import argparse
    assert sys.flags.isolated and not sys.flags.optimize
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("mode",choices=("check","layout","open"))
    parser.add_argument("seed",type=int,choices=(1,2,3))
    parser.add_argument("arm",choices=tuple(PLAN))
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    # The older UI expects a module-level backend. Set it before creating any
    # objects or starting background workers, only in this isolated process.
    assert room.bench.Desk is bench.Desk and room.bench.worlds is bench.worlds
    assert issubclass(room.WindowDesk,bench.Desk)
    if args.mode!="layout":
        root=bench.paths(args.home,args.seed,args.arm)
        result=bench.read(root/"exam0.json")["proof"]
        assert result==bench.read(root/"repeat0.json")["proof"]
        assert result["identity"]==bench.read(root/"check.json")
    room.bench=bench
    if args.mode=="check":
        with torch.no_grad():room.check(args.home,args.seed,args.arm)
        print("MUSICROOM",args.seed,args.arm,"simulator verified")
    else:room.window(args.home,args.seed,args.arm,args.mode=="layout")


if __name__=="__main__":main()
