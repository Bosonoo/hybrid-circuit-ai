"""PINWIRE. Cross-check all Taylor enclosures using the numerical reference."""
import argparse
import csv
from decimal import Decimal as D, localcontext
import shutil
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwire_refit as old
import midwire_fit as mid
from midwire_stress import confirmed
import pairwire as library
import pinwire_jet as jets
import pinwire_reference as ref

S = jets.I.S
ORDERS = (1,2,3,4)


def parse(text):
    p=argparse.ArgumentParser(description=text)
    p.add_argument("work",type=Path)
    p.add_argument("group",choices=("dev","rep"))
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    old.setup()
    return args


def guard(cfg,limit):
    if time.monotonic()-old.START >= limit:
        raise RuntimeError("PINWIRE traversal cutoff")
    if shutil.disk_usage(cfg.work).free < 17*2**30:
        raise RuntimeError("Storage floor")
    # Intermediate predictions and fitted copies are held only in process memory.
    files=library.BASE.glob("pairwire_pin_*.csv")
    if sum(p.stat().st_size for p in files)>128*2**20:
        raise RuntimeError("Output cap")


def models(cfg):
    local=mid.root(cfg.work)
    if cfg.group=="dev":
        plans=old.ARMS
        read=lambda i,a:old.trained(old.folder(cfg.work),i,a)
    else:
        with (library.BASE/"pairwire_mid_fits_001.csv").open("r",encoding="ascii") as f:
            rows=list(csv.DictReader(f))
        proven=[{k:str(v) for k,v in r.items()} for r in confirmed(local)]
        assert rows==proven and len(rows)==24
        plans=mid.PLANS
        read=lambda i,a:mid.read(local,i,a)
    for i,a in (plans[::-1] if cfg.reverse else plans):
        yield dict(seed=i,arm=a),read(i,a)


def sign(b):
    lo,hi=b
    assert hi>=lo
    return int(lo>0)-int(hi<0)


def box(t,v):
    a,b=t
    assert a<=b and v.is_finite()
    with localcontext() as ctx:
        ctx.prec=ref.PRECISION+70
        # No tolerance or estimated decimal uncertainty added to the interval.
        assert a <= v*S <= b
    return dict(low=a,high=b,sign=sign(t),decimal=format(v,".28E"))


def check(net,tag,r,reverse):
    t=jets.enclose(net,r,reverse)
    baseline,z=jets.coefficients(t,r)
    second,average=ref.audit(net,r,reverse=not reverse)
    rows=[]
    assert all(v[0]==second[0][0] for v in second.values())
    for j in sorted(t):
        for k,q in enumerate(t[j]):
            rows.append(dict(**tag,r=r,j=j,k=k,**box(q,second[j][k])))
    focus=[dict(**tag,r=r,k=-1,**box(baseline,second[0][0]))]
    for k,c in enumerate(z):
        val=average[k]
        if k<r:
            # Tiny sums in the finite-precision reference may have either
            # sign. Their mathematical value is exactly zero.
            assert sign(c)==0 and abs(val) < D("1e-58")
            val=D(0)
        focus.append(dict(**tag,r=r,k=k,**box(c,val)))
    return rows,focus


def save(cfg,name,rows):
    def key(d):
        return tuple(d.get(k,-1) for k in ("seed","arm","r","n","j","k"))
    keys=[key(row) for row in rows]
    assert len(keys)==len(set(keys))
    library.table("pin_"+cfg.group+"_"+name,sorted(rows,key=key),cfg.write)


def run(cfg):
    guard(cfg,14400)
    details=[]
    focus=[]
    for tag,net in models(cfg):
        for r in (ORDERS[::-1] if cfg.reverse else ORDERS):
            guard(cfg,14400)
            rows,a=check(net,tag,r,cfg.reverse)
            details.extend(rows)
            focus.extend(a)
        print(tag,round(time.monotonic()-old.START,3),flush=True)
    guard(cfg,14400)
    save(cfg,"terms",details)
    save(cfg,"contrast",focus)
    guard(cfg,14400)


if __name__=="__main__":
    run(parse(__doc__))
