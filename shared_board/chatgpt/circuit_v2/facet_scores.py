"""FACET. Publish grouped goal training and CPU evidence. Retain attempts and both sides of every comparison."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import facet_fit as fit
import facet_data as deck
from facet_data import ROWS
from facet_cases import lock,COURSES,PARENTS,STEPS,signature
H=report.DATA


def take(p,lines=False):
    return report.read(p.relative_to(H),lines=lines)


def inputs(t,i):
    p=deck.folder(H,i)
    if not (p/"settings.json").is_file():
        return False
    cfg=take(p/"settings.json")
    assert cfg["code"]==deck.code()
    assert cfg["lock"]==lock()==fit.SEAL and cfg["seed"]==i and cfg["overlap"]==0
    for course,r in cfg["schedule"].items():
        assert r["stream"]==deck.sha(p/(course+".u16"))
        t["data"].append(dict(seed=i,version=course,prior=cfg["prior"],code=signature(cfg["code"]),
            **{k:cfg[k] for k in ("steps","batch","ticks","alphabet","held","lock","histories","episodes","lessons","overlap")},
            **{k:r[k] for k in ("stream","responses","contacts")},source=deck.sha(p/"settings.json"),
            **{"count_"+k:v for k,v in cfg["counts"].items()},**cfg["matched"],
            **{"practice_"+k:v for k,v in r["audit"].items()},
            **{"previous_"+k:v for k,v in cfg["earlier"].items()},**{"code_"+k:v for k,v in cfg["code"].items()}))
        for idx,proof in enumerate(r["row_hashes"]):
            t["streams"].append(dict(seed=i,version=course,position=idx,changed=int(idx in ROWS),proof=proof))
    x,c=fit.data(H,i,"tied")
    return True


def phases(t,a,i,k):
    p=fit.folder(H,a,i,k,"home")
    if not p.is_dir():
        return
    tag=dict(arm=a,seed=i,version=k)
    for attempt in sorted(p.iterdir()):
        if not (attempt/"settings.json").exists():
            continue
        reg=take(attempt/"settings.json")
        assert reg["arm"]==a and reg["seed"]==i and reg["version"]==k and reg["held"]==lock()
        assert reg["course"]==fit.SEAL and reg["code"]==fit.code()
        phase=reg["phase"]
        assert attempt.name==phase+str(reg["attempt"])
        what=dict(**tag,phase=phase,attempt=reg["attempt"],receipt=fit.digest(attempt/"settings.json"))
        success=attempt/"verified.json"
        stop=attempt/"stopped.json"
        if not success.exists():
            bad=take(stop) if stop.exists() else {}
            t["runs"].append(dict(**what,status="stopped" if bad else "pending",**bad))
            continue
        assert not stop.exists()
        d=take(success)
        pth=fit.folder(H,a,i,k,phase)
        assert d==take(pth/"approved.json")
        assert d["phase"]==phase and d["attempt"]==reg["attempt"]
        src,_=fit.source(H,a,i)
        _,c=fit.data(H,i,k)
        cfg=take(pth/"settings.json")
        assert cfg==fit.method(H,a,i,k,src,c) and fit.signature(cfg)==d["settings"]
        progress=take(pth/"steps.jsonl",True)
        q=take(pth/"proof.json")
        pre=phase=="pre"
        ck=fit.verify(cfg,progress,q,pre)
        assert fit.digest(pth/"steps.jsonl")==d["steps"] and fit.signature(q)==d["proof"]
        assert ck["sha256"]==d["checkpoint"]==fit.digest(pth/("u%06d.pt"%ck["step"]))
        if not pre:
            ref=fit.folder(H,a,i,k,"pre")
            assert q==take(ref/"proof.json") and progress[0]["model"]==take(ref/"approved.json")["flat"]
        watch=take(attempt/"samples.jsonl",True)
        assert fit.digest(attempt/"samples.jsonl")==d["samples"] and len(watch)==d["checks"]
        assert min(s["disk"] for s in watch)>=12288 and max(s["celsius"] for s in watch)<82
        t["runs"].append(dict(**what,status="verified",updates=d["step"],from_step=progress[0]["step"],
             frozen=q["frozen"],course=cfg["dataset"],parent=src["parent"],contacts=cfg["active"],targets=cfg["teachers"],coefficients=cfg["total"],delta=cfg["added"],active=cfg["trainable"],
             parity=progress[0]["parity"],live_delta=cfg["state_added"],settings=d["settings"],
             proof=d["proof"],signals=q["n"],steps=d["steps"],checkpoint=d["checkpoint"],
             trained=progress[-1]["weights"],resume=ck["flat"],losses=signature(q["losses"]),
             actions=q["decisions"],full_state=q["model_optimizer_state"],rate=progress[-1]["rate"],
             training=progress[-1]["seconds"],peak=progress[-1]["peak"],live=progress[0]["initial_scalars"],
             checks=d["checks"],samples=d["samples"],cooling=d["cooling"],wall=d["wall"],
             hottest=max(r["celsius"] for r in watch),least_disk=min(s["disk"] for s in watch),
             goal_lr=cfg["lr"][0],warm=cfg["warm"],clip=cfg["clip"],
             beta1=cfg["betas"][0],beta2=cfg["betas"][1],decay=cfg["decay"],backend=cfg["backend"],
             batch=cfg["batch"],ticks=cfg["ticks"],salt=cfg["salt"],framework=cfg["framework"],
             **{"code_"+s:v for s,v in cfg["code"].items()}))
        for r in progress:
            if r["kind"]=="train":
                losses={}
                for n,(cost,positions) in zip(("any","linked","brief","end"),r["costs"],strict=True):
                    losses[n+"_sum"]=cost
                    losses[n+"_n"]=int(positions)
                t["steps"].append(dict(**what,step=r["step"],count=r["n"],loss=r["loss"],mean=r["grad"],
                    maximum=r["max_grad"],rate=r["rate"],seconds=r["seconds"],goal_lr=r["lr"][0],**losses))
            if r["kind"]=="flow":
                t["flow"].append(dict(**what,step=r["step"],goal=r["gradients"][0],inward=r["inward"],outward=r["outward"]))


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        if not inputs(t,i):
            continue
        for a in PARENTS:
            for k in COURSES:
                phases(t,a,i,k)
    for name,batch in t.items():
        size=118 if name=="runs" else 920
        for j in range(0,len(batch),size):
            report.output("facet_"+name+"_%02d.csv"%(1+j//size),batch[j:j+size])
    print("FACET",len(t["data"]),len(t["runs"]),len(t["steps"]))


if __name__=="__main__":
    emit()
