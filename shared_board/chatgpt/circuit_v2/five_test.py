"""Previously unused name values on a held drawing, same three frozen models."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from fit_mature import parent_check
import quill_test
import release
from trainer import now


def verdict(base,new):
    original={(v["test"],v["name"]) for v in base["rows"] if v["exact"]}
    current={(v["test"],v["name"]) for v in new["rows"] if v["exact"]}
    lost=sorted(original-current)
    summary={q["test"]:q["exact"] for q in new["panels"]}
    late=summary["late"]
    changed=summary["corrected_late"]
    critical=[v for v in lost if v[0].endswith(("drawing","ball"))]
    return dict(lost=lost,critical=critical,late=late,corrected=changed,
                passed=min(late,changed)>=9 and not critical)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    models={k:parent_check(getattr(a,k),k+".json") for k in ("dock","quill","nib")}
    assert all(r["verified"] and r["seed"]==models["dock"]["seed"] for r in models.values())
    for stage in ("quill","nib"):
        assert models[stage]["source"]==models["dock"]["sha256"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(at=now(),seed=models["dock"]["seed"],
             checkpoints={k:v["checkpoint"] for k,v in models.items()},
             digests={k:v["sha256"] for k,v in models.items()},
             updates=0,device="cpu",os_input=False,usd=0.,privileged="direct characters",
             sources=ck.source()))
    for key,info in models.items():
        t=time.perf_counter()
        net,d=assembly.load(info["checkpoint"],"cpu")
        release.legacy().cl.FAST["on"]=False
        results=quill_test.examine(net.core,"five")
        if key=="dock":
            base=results
        grade=verdict(base,results)
        assert all(torch.equal(v,net.state_dict()[k]) for k,v in d["model"].items())
        ck.record(folder/(key+".json"),dict(**results,verdict=grade,seconds=time.perf_counter()-t))
        print(key,grade,flush=True)
        del net,d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for opt in ("name","dock","quill","nib"):
        p.add_argument("--"+opt,required=True)
    run(p.parse_args())
