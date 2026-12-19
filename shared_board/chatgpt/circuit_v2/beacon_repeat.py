"""A duplicated frame is still the same image. Compare the same learned weights."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import time

import torch
import assembly
import beacon_test as first
import checkpoint as ck
from fit_mature import parent_check
from folio_origin import lesson
from trainer import now
from visit_full import fp

OFFSET=830003


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    seed=args.seed
    old=ck.private(f"v2beacons{seed}")
    assert (old/"done.json").is_file()
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    path=f"v2beacon{seed}/deploy.pt"
    lesson(parent_check(path,"beacon.json"),parent_check)
    net,source=assembly.load(path,args.device)
    assert net.core.seed==seed and source["config"]["stage"]=="rehearse_beacon"
    config=dict(seed=seed,device=args.device,ticks=first.TICKS,
                os_input=False,updates=0,usd=0.,at=now(),sources=ck.source(),
                checkpoint=path,sha256=fp(path))
    ck.record(out/"settings.json",config)
    names=set()
    for offset in (0,OFFSET):
        origin,rows=first.course(seed,offset)
        assert all(r["name"] not in names for r in rows)
        names.update(r["name"] for r in rows)
        for steady in ([True] if offset==0 else [False,True]):
            net.consistent=steady
            start=time.perf_counter()
            trials=list(first.trial(net,seed,args.device,origin,rows))
            ck.record(out/f"panel_{int(offset>0)}_{int(steady)}.json",dict(origin=origin,questions=rows,
                      steady=steady,tests=trials,seconds=time.perf_counter()-start))
    ck.record(out/"done.json",dict(complete=True,seed=seed))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
