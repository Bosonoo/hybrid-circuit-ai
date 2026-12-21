"""SIDELIGHTR uninterrupted writing. A separate process replays the pre-view contacts."""
from pathlib import Path
import argparse
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_run as base
import sidelightr_fit as lesson
import sidelightr_open as view
import sidelight_grade as grade
from midstream_run import (read,digest,store,private,signature,PANELS,DRAWS,N,PARENTS,randoms,
                             prompts,begin,aftermath,fingerprint,old)
from marginaliar_release import RELEASE
from sidelight_run import snapshot,saved,pack,control

VARIANTS=("lexical","scramble")

FILES=("sidelightr_open","sidelightr_run","sidelightr_cell","sidelightr_fit","sidelight_run","sidelight_open","sidelight_grade","sidelight_fit","sidelight_lessons",
       "sidelight_cell","midstream_cases","midstream_run","marginalia_run","marginalia_cell",
       "marginaliar_release","inset_cell","inset_body","foldback_run","foldback_cases")


def folder(h,a,i,k):
    return h/("v2sidelightrread"+k+a+str(i))


def design(h,a,i,k,take=read):
    assert k in VARIANTS
    p=lesson.folder(h,a,i)
    cfg=lesson.settings(h,a,i,take)
    assert take(p/"settings.json")==cfg
    w=lesson.load(p,take)["fits"][k]
    assert take(p/"check.json")==lesson.receipt(p)
    bp=base.folder(h,a,i)
    assert take(bp/"settings.json")==base.settings(h,a,i)
    return dict(actor=a,seed=i,arm=k,model=cfg["body"],history=cfg["prior"],
        calibration=digest(p/"trained.json"),baseline=digest(bp/"settings.json"),gate=w["proof"],
        threshold=w["threshold"],version=str(torch.__version__),gain=view.GAIN,release=RELEASE,
        replay=base.NEXT,extra=view.ROWS*view.FEATURE+1,
        code={s:digest(Path(__file__).with_name(s+".py")) for s in FILES})


def actor(h,a,i,k):
    parent=lesson.base.parent
    w,lighting,tiles,_=parent.circuit(h,a,i,parent.design(h,a,i))
    settings=old.folder(h,a,i,"independent")
    source=old.paper(settings,base.SOURCE,read(settings/"settings.json"))
    weights=lesson.load(lesson.folder(h,a,i))["fits"][k]
    return (w.reader,w.port.mask,source),view.pair(w),view.Vision(lighting,tiles),weights


def ask_once(module,i,panel,d):
    legacy,w,eye,model=module
    reader,mask,_=legacy
    start,state=begin(legacy,i,panel,d)
    drafts,tail,taps,snap,trace=view.write(w[0],eye,state,model,view.cue_view(w[0],prompts(panel)),
                                         start,randoms(i,panel,d))
    # Page and receipt clamped during the two independent unaided questions.
    after=aftermath(reader,mask,randoms(i,panel,d),tail[:-2])
    assert fingerprint(tail)==trace["state"]
    books=[]
    for j,draft in enumerate(drafts):
        b=dict(story=draft,**{k:v[j] for k,v in after.items()})
        if start is not None:
            b["opening"]=start[j]
        books.append(pack(b,reader))
    return dict(books=books,taps=taps,run=trace),snap


def perform(module,i,panel,d,r,snap,prior):
    _,writers,eye,model=module
    answers,proof=view.probe(writers,eye,snap,r["taps"],randoms(i,panel,d),
                                    prior[d],prior[1-d],model)
    return dict(probe=answers,sights=proof)


def run_once(p,module,i,panel,prior,src):
    t=time.monotonic()
    baseline=[[pack(b,module[0][0]) for b in xs] for xs in prior]
    trials=[]
    for d in DRAWS:
        r,snap=ask_once(module,i,panel,d)
        f=saved(p,panel,d)
        if not f.exists():
            with f.open("xb") as out:
                torch.save(snap,out)
        assert snapshot(torch.load(f,map_location="cpu",weights_only=True))==snapshot(snap)
        r.update(perform(module,i,panel,d,r,snap,prior))
        r.update(state=snapshot(snap),proof=digest(f))
        trials.append(r)
        print(panel,d,r["run"]["decisions"],r["run"]["reached"],flush=True)
    items,score=grade.checks(trials,baseline,panel)
    raw=p/(panel+".private")
    private(raw,dict(active=trials,control=baseline))
    return dict(panel=panel,settings=digest(p/"settings.json"),prior=src,work=digest(raw),items=signature(items),
        score=score,seconds=time.monotonic()-t)


def verified(h,a,i,k,panel,take=read):
    p=folder(h,a,i,k)
    proof=take(p/(panel+".json"))
    assert proof["panel"]==panel and proof["settings"]==digest(p/"settings.json")
    prior,stamp=control(h,a,i,panel,take)
    assert stamp==proof["prior"]
    f=p/(panel+".private")
    assert digest(f)==proof["work"]
    data=read(f)
    assert [[grade.metadata(x) for x in b] for b in data["control"]]==prior
    for d,row in enumerate(data["active"]):
        assert digest(saved(p,panel,d))==row["proof"]
    items,score=grade.checks(data["active"],data["control"],panel)
    assert score==proof["score"] and signature(items)==proof["items"]
    return data,items,proof


def receipt(p,panel,data):
    return dict(source=digest(p/(panel+".json")),matches=signature([
        [row["state"],row["sights"],row["probe"]] for row in data["active"]]),
        active=sum(v["run"]["reached"] for v in data["active"]))


def never(p,panel,src,prior):
    # An abstaining current is mathematically identical to direct under a strict > 1 rule.
    # This is a reference to the original output. No new run or restart is counted.
    assert read(p/"settings.json")["threshold"]==1.
    _,s=base.audit(panel,prior)
    positions=sum(max(0,len(x["story"]["ids"])-int(x["story"]["reason"]!="end")) for d in prior for x in d)
    return dict(settings=digest(p/"settings.json"),control=src,level=1.,positions=positions,
                starts=s["n"],ready=s["ready"],pairs=s["both"],strict=0,look=0)


@torch.inference_mode()
def run(h,a,i,k,panel,restart=False):
    cfg=design(h,a,i,k)
    p=folder(h,a,i,k)
    prior,src=control(h,a,i,panel)
    p.mkdir(exist_ok=True)
    path=p/"settings.json"
    if not path.exists():
        assert not restart and panel=="carry"
        store(path,cfg)
    assert read(path)==cfg
    if cfg["threshold"]==1.:
        result=never(p,panel,src,prior)
        ref=p/(panel+"_constant.json")
        if not ref.exists():
            assert not restart
            store(ref,result)
        assert read(ref)==result
        print(a,i,k,panel,"unreachable",result["positions"],result["ready"],flush=True)
        return
    module=actor(h,a,i,k)
    out=p/(panel+".json")
    if not out.exists():
        assert not restart
        store(out,run_once(p,module,i,panel,prior,src))
    data,_,proof=verified(h,a,i,k,panel)
    if restart:
        for d,r in enumerate(data["active"]):
            snap=torch.load(saved(p,panel,d),map_location="cpu",weights_only=True)
            assert snapshot(snap)==r["state"]
            again=perform(module,i,panel,d,r,snap,prior)
            assert every_equal(again,r)
        report=receipt(p,panel,data)
        f=p/(panel+"_restart.json")
        if not f.exists():
            store(f,report)
        assert read(f)==report
    print(a,i,panel,restart,proof["score"],flush=True)


def every_equal(check,original):
    return all(check[k]==original[k] for k in ("sights","probe"))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("k",choices=VARIANTS)
    cli.add_argument("panel",choices=PANELS)
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
