"""Time each fit in isolation and then check the exact graphs measured.

Keep all three graph instances, but never run the candidates together.
Only numerical verification can overlap unrelated work after the timings.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from device_clock import run,validate


def main(a):
    tests=[]
    for i in (1,2,3):
        s=SimpleNamespace(ticks=3000,checkpoint=a.stem+str(i)+"/"+a.leaf,
                  name=a.name+str(i),pace=False,verify=True,seed=a.seed,load="isolated")
        net,step,folder,options=run(s,True)
        assert net.core.seed==i
        tests.append((net,step,folder,options))
    print("Isolated timings complete. Checking recorded programs.",flush=True)
    failed=[]
    for entry in tests:
        try:
            validate(*entry)
        except AssertionError:
            failed.append(entry[0].core.seed)
    if failed:
        raise AssertionError(("invalid graph",failed))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--name",required=True)
    parser.add_argument("--stem",default="v2fine")
    parser.add_argument("--leaf",choices=("u000250.pt","u000600.pt"),default="u000250.pt")
    parser.add_argument("--seed",type=int,default=14210977)
    main(parser.parse_args())
