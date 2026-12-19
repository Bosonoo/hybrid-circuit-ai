"""Use one saved SIFT model on spoken interaction and process resumption."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as a
import assembly
import checkpoint as ck
import defer_live as live
from fit_mature import parent_check
import release
import sift
import six_test as six
from trainer import now


@torch.no_grad()
def run(opts):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    if Path(opts.checkpoint).name=="recent.pt":
        import sift_recent
        name,model="recent",sift_recent.Recent
    else:
        name,model="sift",sift.Sift
    source=parent_check(opts.checkpoint,name+".json")
    net,d=assembly.load(opts.checkpoint,"cpu")
    assert type(net) is model and d["config"]["stage"]==source["stage"]=="rehearse_"+name
    seed=net.core.seed
    assert seed==source["seed"]
    root=ck.private(opts.name)
    root.mkdir(exist_ok=False)
    prior=ck.locate(opts.checkpoint).parent
    common=dict(task=opts.task,seed=seed,method=name,parent=source["source"],checkpoint=opts.checkpoint,
                sha256=source["sha256"],dock=source["dock_sha"],device="cpu",usd=0.,os_input=False,updates=0)
    ck.record(root/"settings.json",dict(**common,sources=ck.source(),at=now()))
    if opts.task=="replay":
        print(a.restore(root,prior.name,net.core,source),flush=True)
        return
    if opts.task=="six":
        cases=list(six.panels(True))
        for j,pack in enumerate(cases):
            block=six.examine(net.core,pack)
            ck.record(root/f"six_{j}.json",block)
            print(j,pack["changed"],round(time.perf_counter()-start,2),flush=True)
        origin=six.FRESH
    else:
        cases=list(live.generate())
        origin=live.ORIGIN
        ref=ck.private(f"v2deferlive{seed}after")
        assert json.loads((ref/"live.json").read_bytes())["proof"]==six.fingerprint(cases)
        for j,pack in enumerate(cases):
            trial=live.exercise(net.core,pack)
            prev=json.loads((ref/f"live_{j}.json").read_bytes())
            assert all(all(z[k]==v[k] for k in ("heard","wanted","question","role","condition"))
                for z,v in zip(trial["cases"],prev["cases"],strict=True))
            ck.record(root/f"live_{j}.json",trial)
            print(j,pack["role"],sum(t["answer"]==t["wanted"] for t in trial["cases"]),flush=True)
    ck.record(root/(name+"_exam.json"),dict(**common,cases=cases,proof=six.fingerprint(cases),origin=origin,
                                       seconds=time.perf_counter()-start))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--task",choices=("replay","six","live"),required=True)
    run(p.parse_args())
