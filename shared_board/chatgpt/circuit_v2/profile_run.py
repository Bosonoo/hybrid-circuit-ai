"""Separate order computation, reading only published synthetic decisions.

Preserve the measurement interface. Different result names are compulsory,
so the older order witnesses remain unmodified even when optima agree.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import shutil
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import factortable_layout as io
import sameorder_run as old
import sameorder_partial as prior
import sameorder_exact as earlier
import profile_order as solver
import profile_proof as verifier

PREFIX="orderprofile_"


def read(label):
    assert label.startswith("sameorder_")
    return io.load(PREFIX+label.removeprefix("sameorder_"))


def run(partial,reverse,tick):
    # Scope this substitution to this process and undo it before returning.
    api=SimpleNamespace(solve=solver.solve,prove=verifier.prove,cost=earlier.cost)
    assert old.exact is prior.exact is earlier and prior.io is io
    try:
        old.exact=prior.exact=api
        prior.io=SimpleNamespace(load=read)
        if partial:
            return prior.run(reverse,tick)
        return old.run(reverse,tick)
    finally:
        old.exact=prior.exact=earlier
        prior.io=io


def reconcile(label):
    def projection(items):
        return [{k:v for k,v in row.items() if k!="order"} for row in items]
    a=projection(io.load("sameorder_"+label))
    b=projection(io.load(PREFIX+label))
    if a!=b:
        raise ArithmeticError("different result for "+label)
    print("Reconciled",label,len(a))


def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("--reverse",action="store_true")
    par.add_argument("--write",action="store_true")
    par.add_argument("--partial",action="store_true")
    par.add_argument("--compare",action="store_true")
    par.add_argument("--elapsed",type=float,default=0.)
    args=par.parse_args()
    start=time.monotonic()
    bound=1200 if args.partial else 2400
    stem="partial_" if args.partial else ""
    if args.compare:
        assert not args.reverse and not args.write
        for label in ("weights","orders","costs"):
            reconcile(stem+label)
        if not args.partial:
            reconcile("panels")
        return
    assert 0<=args.elapsed<bound and not(args.reverse and args.write)
    def tick():
        elapsed=time.monotonic()-start
        if elapsed+args.elapsed>=bound:
            raise TimeoutError("reproduction allowance")
        return elapsed
    def guard():
        tick()
        if shutil.disk_usage(HERE).free<17*2**30:
            raise OSError("free space")
        if sum(f.stat().st_size for f in io.FILES.glob("factortable_"+PREFIX+"*"))>52*2**20:
            raise OSError("record size")
    guard()
    tables=run(args.partial,args.reverse,tick)
    for label,items in tables:
        guard()
        io.save(PREFIX+stem+label,items,args.write,per=2200)
    guard()
    for row in tables[-1][1]:
        print(*(row[x] for x in ("table","seed","mode","T","L","S")))
    print("Elapsed",tick())


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("run isolated Python with assertions")
    main()
