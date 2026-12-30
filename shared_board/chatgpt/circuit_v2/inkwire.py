"""INKWIRE. Reconstructing initial weights without any optimizer calls."""
import argparse
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinwire_certify as c
import pinwire_finite as f


def widths(r):
    values=(min(n for n in f.orders(r) if n>=6),12,1536)
    assert set(values)<=set(f.orders(r))
    return values


def starting(work,tag):
    i,a=tag["seed"],tag["arm"]
    if i<100:
        target=c.old.reference("fits",i,a)["first"]
    else:
        target=c.mid.receipt(c.old.folder(work).parent/"v2midwire30",i,a)["fit"]["initial"]
    net=c.old.original.initial(None,a,i)
    assert c.old.lib.digest(net)==target
    return net.eval()


@torch.no_grad()
def run(cfg):
    jets=cfg.stage=="coefficients"
    stop=14400 if jets else 3600
    c.guard(cfg,stop)
    first,second=[],[]
    # Confirm the correspondence but never use the trained parameters as inputs.
    for tag,traced in c.models(cfg):
        net=starting(cfg.work,tag)
        assert c.old.lib.digest(net)!=c.old.lib.digest(traced)
        if not jets:
            net.double()
        for r in sorted(c.ORDERS,reverse=cfg.reverse):
            c.guard(cfg,stop)
            if jets:
                series,signs=c.check(net,tag,r,cfg.reverse)
                first.extend(series)
                second.extend(signs)
            else:
                for n in sorted(widths(r),reverse=cfg.reverse):
                    data,rec=f.grade(net,tag,r,n,cfg.reverse)
                    first.extend(data)
                    second.append(rec)
        print(tag,cfg.stage,round(time.monotonic()-c.old.START,3),flush=True)
    c.guard(cfg,stop)
    c.save(cfg,"cold_terms" if jets else "cold_finite",first)
    c.save(cfg,"cold_contrast" if jets else "cold_width",second)
    c.guard(cfg,stop)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("group",choices=("dev","rep"))
    p.add_argument("stage",choices=("coefficients","finite"))
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--write",action="store_true")
    c.old.setup()
    run(p.parse_args())
