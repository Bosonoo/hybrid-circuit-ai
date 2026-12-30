"""Additional search limited to the eight initial intervals still open.

Run after freedonor_grade.py. Retain the earlier scores. No test threshold,
matrix, objective or scored observation changes in this follow-up.
"""
from pathlib import Path
import argparse
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_layout as gl
import freedonor_grade as fd
import freedonor_core as opt
import freedonor_verify as read


LIMIT = 9100
PIN = "d672639995bb61026e1bb9613c7d81ee0ada56c0f6812b4755317b1ca6dfc59b"


def improve(h, earlier, pred):
    k = fd.identifier(earlier)
    assert k[-1] == "random" and earlier["panel"]=="p" and earlier["side"]=="max"
    p,m,r = fd.fc.decks(k[0], k[2], final=True)
    a,g,b = fd.build(m, p, pred, "max")
    # Same traversal and sweep count as the first analysis. The cap
    # alone changes. Intersect the two independently valid intervals.
    lo, got, x, y, ne, nr, proof = opt.solve(a,g,b,LIMIT,32)
    rc = gl.code([m[j][1] for j in x])
    cc = gl.code([m[j][0] for j in y])
    wp,wr,used = fd.check(p,m,r,pred,rc,cc)
    assert wp == len(p)-got
    high = len(p)-lo
    start, end = int(earlier["low"]),int(earlier["high"])
    assert wp >= start and wp <= high and wp <= end
    return dict(zip(read.FIELDS,h),panel="p",side="max",early_low=start,early_high=end,
                low=wp, high=min(end,high),gap=min(end,high)-wp,rows=rc,cols=cc,prefixes=used,
                w_p=wp,w_r=wr,buckets=ne,relax=nr,limit=LIMIT,proof=proof)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true")
    cli.add_argument("--reverse",action="store_true")
    cli.add_argument("--elapsed",type=float,default=0,help="prior seconds in this reproduction")
    args=cli.parse_args()
    assert __debug__ and not (args.write and args.reverse)
    assert gl.pin("free_extrema")==PIN
    t0=time.monotonic()
    def guard():
        t=time.monotonic()-t0
        assert args.elapsed>=0 and args.elapsed+t<fd.CAP
        assert shutil.disk_usage(HERE).free>17*2**30
        return t
    guard()
    first=[z for z in gl.load("free_extrema") if int(z["gap"])]
    todo={read.key(z):z for z in first}
    assert len(todo)==len(first)==8
    predictions=fd.match.gather()
    checked={}
    for h in sorted(todo,reverse=args.reverse):
        z=todo[h]
        out=improve(h,z,predictions[fd.identifier(z)])
        checked[h]=out
        print(h, out["low"],out["high"],out["buckets"]+out["relax"],round(guard(),2),flush=True)
    for h,a in read.grids():
        if h in checked:
            p,r,edges,_,_=read.inputs(h)
            read.direct(checked[h],edges,a,p,r)
    gl.save("free_extra",[checked[h]for h in sorted(checked)],args.write)
    print("Exact",sum(1 for q in checked.values() if not q["gap"]),"of 8",round(guard(),2))


if __name__=="__main__":
    main()
