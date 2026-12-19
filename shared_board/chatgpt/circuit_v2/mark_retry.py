"""Compare the fixed global shortlist against a native field under the cursor."""
import argparse
from pathlib import Path
import sys
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import mark_probe as parent
from mark_probe import ck,assembly,pane,now,parent_check
import mark_near


FRESH=(23990599,24040609)


def match(before,z):
    assert len(before)==len(z)
    for a,b in zip(before,z,strict=True):
        common=set(a)-{"body","offset"}
        assert set(a)==set(b) and all(a[k]==b[k] for k in common)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,a.device)
    seed=net.core.seed
    ref=parent_check(a.checkpoint,"greet.json")
    assert ref["seed"]==seed and ref["verified"]
    src=ck.private(f"v2markverified{seed}")
    first=json.loads((src/"mark.json").read_bytes())
    assert (first["sha256"],first["device"])==(ref["sha256"],a.device)
    meta={k:first[k] for k in ("seed","checkpoint","sha256","labels","device","threshold","os_input","updates","usd")}
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source(),fresh=FRESH))
    pad=pane.Pad("cpu")
    assert torch.all(pad.atlas[:,0]==0.)
    start=time.perf_counter()
    actual=parent.actual(net,pad,seed,a.device,mark_near.locate)
    match(json.loads((src/"actual.json").read_bytes()),actual)
    ck.record(folder/"actual.json",actual)
    for name,origins in (("original",(23910583,23960597)),("fresh",FRESH)):
        begin=time.perf_counter()
        rows=list(parent.fresh(net,pad,seed,a.device,mark_near.locate,origins))
        if name=="original":
            match(first["rows"],rows)
        ck.record(folder/(name+".json"),dict(**meta,origins=origins,rows=rows,seconds=time.perf_counter()-begin))
        print(seed,name,len(rows),round(time.perf_counter()-begin,2),flush=True)
    ck.record(folder/"done.json",dict(**meta,matched=True,seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(p.parse_args())
