"""Same pre-change history, including complete live tensors and first ten future ticks."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import checkpoint as ck
from fit_mature import parent_check
from mid_test import Active,Arm,Pause,State,Talk,app
from open_story import Live,Return,Stitch,Focus,Timed,Loaded
from trainer import now
from visit_full import read,fp


def load(folder,o):
    info=json.loads((folder/f"cut_{o}.json").read_bytes())
    for name,digest in (("snapshot","sha256"),("ten","ten_sha256")):
        assert ck.locate(info[name]).parent==folder and info[digest]==fp(info[name])
    with torch.serialization.safe_globals([State,Pause,Talk,Active,Arm,app.State,app.Board,app.Events,
                                          Live,Return,Stitch,Focus,Timed,Loaded]):
        live=read(info["snapshot"],"cpu")
        events=read(info["ten"],"cpu")
    return info,live,events


def run(a):
    torch.set_num_threads(1)
    folders=[ck.private(k) for k in (a.control,a.candidate)]
    meta,change=[json.loads((f/"settings.json").read_bytes()) for f in folders]
    for k in ("task","mode","style","origins","seed","device","stops","split","frames","max_prefix",
              "finish","turn","step_ms","wait","os_input","usd"):
        assert meta[k]==change[k]
    assert meta.get("chooser",False)==change.get("chooser",False)
    assert meta["task"]=="cut" and not meta["usd"] and not meta["os_input"]
    stage=change["stage"].removeprefix("rehearse_")
    assert stage in ("hinge","seam","dock","land","mail","visor")
    parent=parent_check(change["checkpoint"],stage+".json")
    assert meta["digest"]==parent["source"]==fp(meta["checkpoint"])
    assert parent["checkpoint_parent"]==meta["checkpoint"]
    output=ck.private(a.name)
    output.mkdir(exist_ok=False)
    ck.record(output/"settings.json",dict(control=a.control,candidate=a.candidate,at=now(),
                device="cpu",stage=stage,seed=meta["seed"],updates=0,os_input=False,usd=0.,
                sources=ck.source(),origins=meta["origins"],mode=meta["mode"],split=meta["split"]))
    results=[]
    for origin in meta["origins"]:
        ia,pa,ta=load(folders[0],origin)
        ib,pb,tb=load(folders[1],origin)
        assert pa["digest"]==meta["digest"] and pb["digest"]==change["digest"]
        same=all(ia[k]==ib[k] for k in ("board","requests","prompt","choices","ink","all_up"))
        if meta.get("chooser"):
            a0,a1=[json.loads((f/f"workspace_{origin}.json").read_bytes()) for f in folders]
            same&=a0==a1 and a0["completed"]==a0["n"] and a0["hidden"]==0.
        gap={k:ck.differences(pa[k],pb[k]) for k in ("sim","world","cut_body","initial","stopped",
                      "original","paint","events","links","slow","streams")}
        gap["ten"]=ck.differences(ta,tb)
        discrete=torch.equal(ta["events"][:,:,12:],tb["events"][:,:,12:])
        passed=discrete and same and max(gap.values())<=1.e-6
        item=dict(origin=origin,display=same,discrete=discrete,passed=passed,**gap)
        ck.record(output/f"match_{origin}.json",item)
        results.append(passed)
        print(origin,same,discrete,max(gap.values()),passed)
    assert all(results)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--control",required=True)
    p.add_argument("--candidate",required=True)
    run(p.parse_args())
