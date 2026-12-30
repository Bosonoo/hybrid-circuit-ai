"""TILTCUT finite audit in plain CPython with assertions enabled."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from tiltcut import cases, spectrum_check, one_vertex
from tiltcut_entropy import grid


def report(name,rows,keys,write):
    place=HERE/"metrics"/("tiltcut_"+name+"_001.csv")
    rows.sort(key=lambda row:tuple(row[k] for k in keys))
    assert len(rows)==len({tuple(row[k] for k in keys) for row in rows})
    buf=io.StringIO()
    emit=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator="\n")
    emit.writeheader()
    emit.writerows(rows)
    data=buf.getvalue().encode("ascii")
    if write and not place.exists():
        with place.open("xb") as f:
            f.write(data)
    assert place.read_bytes()==data
    print(place.name,len(rows),hashlib.sha256(data).hexdigest(),flush=True)


def measure(reverse,write):
    order=lambda x:list(x)[::-1] if reverse else list(x)
    angles=[]
    one=[]
    entropy=[]
    for stage in order(["weights","single","entropy"]):
        t=time.monotonic()
        if stage=="weights":
            for mode,d,k in order(cases()):
                angles.append(spectrum_check(mode,d,k,reverse))
        if stage=="single":
            for d in order((4,8,16,32,64)):
                for mode,k in order([("cube",0),("slice",d//2),("slice",1)]):
                    one.append(one_vertex(mode,d,k))
        if stage=="entropy":
            for d in order(range(2,8)):
                for q in order((3,4)):
                    entropy.extend(grid(d,q,reverse))
        print(stage,"seconds",round(time.monotonic()-t,3),flush=True)
    report("weights",angles,("family","d","k"),write)
    report("single",one,("family","d","k"),write)
    report("entropy",entropy,("d","q","fractional"),write)
    for table,names in ((angles,"assignments polynomials cuts distinct_cuts"),
                        (entropy,"points directions inspected")):
        print({n:sum(r[n] for r in table) for n in names.split()})
    print([r for r in angles if r["family"]=="tree" or
           r["d"]==8 and r["k"] in (0,4)])
    print([r for r in one if r["d"]==64])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse",action="store_true")
    parser.add_argument("--write",action="store_true")
    cfg=parser.parse_args()
    measure(cfg.reverse,cfg.write)
