"""PLAYHOUSE. Read synthetic text as pixels and operate an offline keyboard.

Run try_playhouse.ps1. The actor cannot reach a real device. Reset forgets a
visit. A stop is always available, including during the model's own turn.
"""
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import reedroom as ui
import playhouse_desk as bench


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home",type=Path)
    parser.add_argument("mode",choices=("check","layout","open"))
    parser.add_argument("seed",type=int,choices=(1,2,3))
    args=parser.parse_args()
    torch=bench.torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    arm,=bench.ARMS
    assert ui.room.bench.Desk is ui.bench.Desk is bench.Desk
    assert issubclass(ui.room.WindowDesk,bench.Desk)
    if args.mode!="layout":
        d=bench.paths(args.home,args.seed,arm)
        first=bench.read(d/"exam0.json")["proof"]
        assert first==bench.read(d/"repeat0.json")["proof"]and first["identity"]==bench.read(d/"check.json")
    # Only change the simulation backend in this isolated process, before
    # creating a window or a thread. Nothing is connected to real input.
    ui.room.bench=ui.bench=bench
    if args.mode=="check":
        with torch.no_grad():ui.room.check(args.home,args.seed,arm)
        print("PLAYHOUSE",args.seed,arm,"simulator verified")
    else:ui.window(args.home,args.seed,arm,args.mode=="layout")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main()
