"""FADEWIRE. Run after the corresponding verified original or replication fits."""
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import fadewire_bound as b
import inkwire as ink

c=ink.c


def guard(cfg):
    c.guard(cfg,3600)
    if sum(p.stat().st_size for p in c.library.BASE.glob("pairwire_fade_*.csv"))>16*2**20:
        raise RuntimeError("FADEWIRE output limit")


def run(cfg):
    rows=[]
    for tag,net in c.models(cfg):
        for cold in ([1,0] if cfg.reverse else [0,1]):
            weights=ink.starting(cfg.work,tag) if cold else net
            op=b.ar.Interval(weights)
            for r in sorted(c.ORDERS,reverse=cfg.reverse):
                guard(cfg)
                rows.append(dict(**tag,cold=cold,**b.find(op.cell,r)))
        print(tag,round(time.monotonic()-c.old.START,3),flush=True)
    guard(cfg)
    rows.sort(key=lambda v:(v["seed"],v["arm"],v["cold"],v["r"]))
    c.library.table("fade_"+cfg.group,rows,cfg.write)
    print(len(rows),"cases",sum(t["exponent"]>0 for t in rows),"resolved",
          round(time.monotonic()-c.old.START,3))
    guard(cfg)


if __name__=="__main__":
    run(c.parse(__doc__))
