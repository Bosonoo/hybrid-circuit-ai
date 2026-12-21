"""MOMENT. Inspect preserved decision contacts, never create a new answer or read a new page."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midstream_run as source
import sidelight_run as old
import sidelightr_run as revised
import sidelightr_cell as sensor
import penlift_scores as guard
from midstream_run import N,STEP,DRAWS,read,store,signature,digest,PARENTS,PANELS

ARMS=("original","scramble","lexical")
CHANNELS=("joint","confidence","other")
LEVELS=(.5,1.,2.)
FILES=("moment","penlift_scores","sidelightr_cell","sidelight_cell","sidelight_run","sidelightr_run",
       "sidelight_grade","sidelight_open","sidelightr_open","midstream_run","midstream_cases")


def folder(h,a,i):
    return h/("v2moment"+a+str(i))


def separate(original,adjusted):
    same=original.clone()
    rest=adjusted.clone()
    same[:,7:11]=adjusted[:,7:11]
    rest[:,7:11]=original[:,7:11]
    return dict(joint=adjusted,confidence=same,other=rest)


def probe(scores,mask,pins,weights,k):
    x,p=sensor.signals(scores,mask,pins,k)
    why={}
    for t,xname in zip(LEVELS,("flat","same","sharp"),strict=True):
        y,q=sensor.signals(scores.double()*t,mask,pins,k)
        assert torch.equal(p.argmax(1),q.argmax(1))
        if t==1.:
            assert torch.equal(x,y)
        for mode,z in separate(x,y).items():
            out=sensor.old.strength(z,weights["w"])
            why[mode+"_"+xname]=out
            why[mode+"_"+xname+"_call"]=out.gt(weights["threshold"]).long()
    assert torch.equal(why["joint_same"],why["other_same"])
    assert torch.equal(why["joint_same"],why["confidence_same"])
    for mode in CHANNELS:
        rise=why[mode+"_flat_call"]-why[mode+"_sharp_call"]
        why[mode+"_toward"]=rise.eq(1).long()
        why[mode+"_away"]=rise.eq(-1).long()
    for j,col in enumerate(sensor.old.FEATURES):
        why["x_"+col]=x[:,j]
    return x,[{col:vec[r].item() for col,vec in why.items()} for r in range(len(x))]


def previous(h,a,i,k,panel,take=read):
    root=source.folder(h,a,i)
    books,items,main=source.verified(root,panel,take)
    file=root/(panel+"_restart.json")
    assert take(file)==source.receipt(root/(panel+".json"),main)
    if k=="original":
        mod=old
        args=(h,a,i)
        weights=old.lesson.inspect(old.lesson.folder(h,a,i),take)
    else:
        mod=revised
        args=(h,a,i,k)
        weights=revised.lesson.load(revised.lesson.folder(h,a,i),take)["fits"][k]
    p=mod.folder(*args)
    c=mod.design(*args)
    assert c==take(p/"settings.json") and weights["threshold"]==c["threshold"]
    fixed=p/(panel+"_constant.json")
    constant=bool(k!="original" and c["threshold"]==1.)
    if constant:
        assert take(fixed)==revised.never(p,panel,digest(file),books)
        stamp=fixed
        data,info=None,None
    else:
        data,info,_=mod.verified(*args,panel,take)
        stamp=p/(panel+"_restart.json")
        assert take(stamp)==mod.receipt(p,panel,data)
    cfg=dict(actor=a,seed=i,arm=k,panel=panel,level=list(LEVELS),at=STEP,cut=c["threshold"],
        model=c["model"],reference=digest(file),threshold=c["gate"],source=digest(stamp),
        constant=int(constant),version=str(torch.__version__),
        code={n:digest(Path(__file__).with_name(n+".py")) for n in FILES})
    return cfg,weights,root,p,books,items,main,data,info


def expected(book,n):
    return book["story"]["ids"][n] if len(book["story"]["ids"])>n else 3


def examined(d,active):
    return active["active"][d]["taps"] if active else [None]*N


def all_sites(h,a,i,k,panel,mask,pins):
    cfg,w,root,p,books,items,main,data,info=previous(h,a,i,k,panel)
    fixed=[]
    actual=[]
    for d in DRAWS:
        traces=examined(d,data)
        state=torch.load(source.saved(root,panel,d),map_location="cpu",weights_only=True)
        assert source.key(state)==main["replay"][d]["witness"]["start"]
        y,_,live=state
        x,metrics=probe(y,mask,pins,w,k)
        u=source.randoms(i,panel,d)
        choice,_=old.view.step_choice(y,mask,u[STEP])
        caps=live.long()
        for j,b in enumerate(books[d]):
            assert int(caps[j])==int(len(b["story"]["ids"])>=STEP)
            t=traces[j]
            at=t["step"] if t else -1
            ready=int(bool(caps[j]) and (at<0 or at>=STEP))
            meta=dict(j=j,draw=d,live=int(caps[j]),ready=ready,prior=int(0<=at<STEP),seen=at)
            row=metrics[j] if caps[j] else {key:-1 for key in metrics[j]}
            if ready:
                assert int(row["joint_same_call"])==int(at==STEP)
            if caps[j]:
                assert int(choice[j])==expected(b,STEP)
            item=items[d*N+j]
            fixed.append(dict(**meta,valid=item["valid"],recall=item["name"],object=item["object"],
                              stamp=item["proof"],**row))
        assert source.key(state)==main["replay"][d]["witness"]["start"]
        if not data:
            continue
        run=data["active"][d]
        logits,body=torch.load(old.saved(p,panel,d),map_location="cpu",weights_only=True)
        assert old.snapshot((logits,body))==run["state"]
        x,metrics=probe(logits,mask,pins,w,k)
        pressure=torch.stack([u[0 if not t else t["step"],j] for j,t in enumerate(traces)])
        choice,_=old.view.step_choice(logits,mask,pressure)
        for j,t in enumerate(traces):
            if t is None:
                continue
            assert float(body[-1][-1][j,0])==0
            assert metrics[j]["joint_same_call"]==1
            assert t["x"]==x[j].tolist() and t["pressure"]==metrics[j]["joint_same"]
            at=t["step"]
            doc=data["control"][d][j]
            assert int(choice[j])==expected(doc,at)
            record=info[d*N+j]
            assert record["step"]==at and record["j"]==j and record["draw"]==d
            modes=run["probe"]
            prior="".join(doc["pieces"][:at])
            impact=guard.collision(prior,modes["denied"][j]["text"],modes["own"][j]["text"])
            out={k:record[k] for k in ("eligible","pair","pixels","exchanged","repair","strict",
                   "displaced","name","old_name","item","old_item","denied","own","twin","done")}
            actual.append(dict(draw=d,j=j,step=at,**impact,**out,**metrics[j]))
        assert old.snapshot((logits,body))==run["state"]
    return cfg,fixed,actual


def scores(fixed,taps):
    assert len(fixed)==2*N and len(taps)==sum(x["seen"]>=0 for x in fixed)
    assert sum(x["joint_same_call"] for x in fixed if x["ready"])==sum(x["step"]==STEP for x in taps)
    yes=1
    out=dict(starts=len(fixed),stopped=sum(1-x["live"] for x in fixed),
             tapped=len(taps),consumed=sum(x["prior"] for x in fixed))
    for sample,series in (("fixed",[x for x in fixed if x["ready"]]),
                          ("reset",[x for x in fixed if x["live"]]),("chosen",taps)):
        out[sample]=len(series)
        for model in CHANNELS:
            names=("toward","away","flat_call","sharp_call","same_call")
            prefix=sample+"_"+model+"_"
            values={k:sum(x[model+"_"+k] for x in series) for k in names}
            out.update({prefix+k:v for k,v in values.items()})
            n=values["toward"]+values["away"]
            assert n<=len(series)
            out[prefix+"cross"]=n
            if model!="other" and sample=="fixed":
                yes*=int(n>=4 and values["toward"]*4>=n*3)
    out["direction_panel"]=yes
    for name in ("split","repair","strict","displaced","exchanged","own","denied","twin","name",
                 "old_name","item","old_item","eligible","pair"):
        out["tap_"+name]=sum(x[name] for x in taps)
    return out


def combined(by_panel):
    if set(by_panel)!=set(PANELS):
        return {}
    cfg=dict(qualifies=1)
    for mode in CHANNELS:
        prefix="fixed_"+mode+"_"
        v={k:sum(t[prefix+k] for t in by_panel.values()) for k in ("cross","toward","away")}
        cfg.update({mode+"_"+k:z for k,z in v.items()})
        if mode!="other":
            cfg["qualifies"]*=int(v["cross"]>=4 and v["toward"]*4>=3*v["cross"])
    return cfg


@torch.inference_mode()
def run(h,a,i,arms,restart=False):
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    reader,mask,_=source.restore(h,a,i)
    pins=sensor.pins(reader,mask)
    for k in arms:
        all_={}
        for panel in PANELS:
            cfg,fixed,taps=all_sites(h,a,i,k,panel,mask,pins)
            s=scores(fixed,taps)
            name=k+"_"+panel
            out=p/(name+".json")
            trial=dict(settings=cfg,fixed=fixed,taps=taps,score=s)
            if not out.is_file():
                assert not restart
                store(out,trial)
            assert read(out)==trial
            if restart:
                check=p/(name+"_restart.json")
                signed=dict(settings=signature(cfg),source=digest(out),repeated=signature([fixed,taps,s]))
                if not check.is_file():
                    store(check,signed)
                assert read(check)==signed
            all_[panel]=s
            print(a,i,k,panel,restart,[s[u] for u in ("fixed","reset","tapped","tap_strict","tap_split")])
        print("combined",combined(all_),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("h",type=Path)
    cli.add_argument("a",choices=PARENTS)
    cli.add_argument("i",type=int,choices=(1,2,3))
    cli.add_argument("arms",choices=ARMS,nargs="+")
    cli.add_argument("--restart",action="store_true")
    run(**vars(cli.parse_args()))
