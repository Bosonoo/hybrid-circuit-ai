"""DRAFTROOMR. Change half the rehearsal stream and evaluate the same tiny contact."""
import os
os.environ.setdefault("RAYON_NUM_THREADS","1")
from pathlib import Path
import sys
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import draftroom_run as before
import draftroomr_cases as cases
from draftroom_run import historical,fit,eye,sha,read,signature,store,keep,old

LOCK="3c12ab6d6b15fa4ae377084c8c68c01df34b1077d0d5fe6e0b5f3ace3426745e"
COU="crossed"
MODES=("direct","rendered","sorted")


def folder(h,i,k):
    return h/("v2draftroomr"+k+str(i))


def deck(port,i):
    def token(t):
        if t not in texts:
            texts[t]=port.encode(fit.clean(t))
        return texts[t]
    texts={}
    tokens=[[],[]]
    labels=[]
    for batch in cases.exposure(i):
        for prior,varied,label in batch:
            tokens[0].append(token(prior))
            tokens[1].append(token(varied))
            labels.append(label)
    steps=cases.STEPS
    n=cases.BATCH
    x=fit.cell.inputs(tokens[0]+tokens[1]).reshape(2,steps,n,-1)
    y=torch.tensor(labels).reshape(steps,n)
    assert x.shape[1:3]==y.shape
    assert (x[0]!=x[1]).any(-1).sum(-1).eq(24).all()
    assert F.one_hot(y,3).sum(1).eq(16).all()
    plan=dict(label_hash=fit.stamp(y),width=x.shape[-1],units=n*steps,
             each_label=n*steps//3,shared=n*steps//2,corpus=len(texts))
    for j,lesson in enumerate(cases.LESSONS):
        plan[lesson]=dict(inputs=fit.stamp(x[j]),pieces=int(x[j].ne(0).sum()))
    return x,y,plan


def config(h,i,k,plan,get=read):
    q=before.folder(h,i)
    original=get(q/"result.json")
    assert get(q/"restart.json")==before.receipt(q,original)
    parent=before.parent(h,i,COU,k,get)
    assert parent==get(q/"settings.json")["parents"][COU+"_"+k]
    assert k in cases.PRIORS and i in (1,2,3) and LOCK==cases.seal()
    code={**before.code(),**{k:sha(Path(__file__).with_name(k+".py"))
          for k in ("draftroomr_cases","draftroomr_run")}}
    return dict(questions=LOCK,family=k,seed=i,parent=parent,earlier=sha(q/"restart.json"),
                code=code,version=str(torch.__version__),course=plan,steps=cases.STEPS,batch=cases.BATCH,
                rate=cases.LR,parameters=fit.cell.PARAMETERS[k],clip=1.,threshold=fit.cell.THRESHOLD,
                optimizer="adam",betas=[.9,.999],epsilon=1.e-8,decay=0.,alphabet=fit.base.ALPHABET)


def material(h,i,port):
    screens,proof=before.material(h,i,port)
    optics,src=eye.load(h/"v2keywaylens","lines")
    tiles,ref=eye.atlas(h)
    assert src["weights"]==proof["lens"] and ref==proof["atlas"]
    def scene(frame,text,tags):
        actual=eye.line(optics["light"],frame,68)
        direct=eye.clean(text)
        code=port.encode(direct)
        equal=int(actual is not None and np.array_equal(actual,direct))
        marks=dict(**tags,exact=equal,message=signature(text),screen=eye.picture(frame),
                   outside=eye.picture(historical.without_line(frame,len(text))))
        return (marks,code,port.encode(actual) if actual is not None and len(actual) else [])
    for t,panel in enumerate((*cases.FRESH,"meaning")):
        rows=[]
        for j,block in cases.blocks(panel):
            layout=eye.layout(cases.SEED+53*i,t*31+j,i-1)
            for y,msg in block:
                r=eye.Reading(tiles,layout.copy(),msg).frame()
                m,ids,z=scene(r,msg,dict(j=j,y=y))
                rows.append((dict(m,bag=signature(sorted(ids))),ids,z))
            if panel in cases.FRESH:
                assert rows[-3][1]!=rows[-2][1] and sorted(rows[-3][1])==sorted(rows[-2][1])
            assert len({x[0]["outside"] for x in rows[-3:]})==1
        screens[panel]=rows
    aside=[]
    for m,j,noun,y,side,s in cases.base.archive.held():
        layout=eye.layout(cases.base.archive.SALT+137*i,m*12+j,i-1)
        rgb=eye.Reading(tiles,layout.copy(),s).frame()
        aside.append(scene(rgb,s,dict(m=m,j=j,noun=noun,y=y,side=side)))
    return screens,aside,dict(**proof,all=signature([r[0] for seq in screens.values() for r in seq]),
                                         earlier=signature([r[0] for r in aside]))


def learn(net,x,y):
    before_fit=fit.fingerprint(net.state_dict())
    net.train().requires_grad_(True)
    opt=torch.optim.Adam(net.parameters(),lr=cases.LR,foreach=False)
    trace=[]
    for step,(obs,label) in enumerate(zip(x,y,strict=True),1):
        length=int(obs.ne(0).sum(1).max())
        pred=net(obs[:,:length])
        loss=F.cross_entropy(pred,label)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        assert torch.isfinite(loss)
        trace.append(dict(step=step,loss=float(loss.detach()),norm=float(norm),
                          hits=int(pred.argmax(1).eq(label).sum()),pieces=int(obs.ne(0).sum())))
        if step%128==0:
            print(step,round(trace[-1]["loss"],4),flush=True)
    net.eval().requires_grad_(False)
    assert before_fit!=fit.fingerprint(net.state_dict())
    return trace


def assess(items,aside):
    totals=[]
    for panel in cases.PANELS:
        for view in MODES:
            rows=items[panel][view]
            val=cases.summary(panel,rows)
            if view=="rendered" and val["seen"]==val["n"]:
                assert rows==items[panel]["direct"]
            if view=="sorted" and panel in cases.EXPLICIT:
                for start in range(0,len(rows),3):
                    l,r=rows[start:start+2]
                    if l["exact"] and r["exact"]:
                        assert l["bag"]==r["bag"]==l["order"]==r["order"]
                        assert l["pick"]==r["pick"]
            totals.append(dict(view=view,**val))
    previous=historical.check(aside)
    return dict(totals=totals,recall=previous,decision=cases.judge(totals,previous))


@torch.no_grad()
def exam(world,net,k):
    screens,aside,stamp=world
    items={panel:{v:old.calculate(rows,net,k,v) for v in MODES} for panel,rows in screens.items()}
    past=old.calculate(aside,net,k,"rendered")
    return dict(items=items,aside=past,inputs=stamp,**assess(items,past))


def validate_one(h,p,i,k,level,get=read):
    c=get(p/"settings.json")
    r=get(p/(level+".json"))
    assert r["seal"]==sha(p/"settings.json") and r["level"]==level
    assert r["initial"]==c["parent"]["origin"]
    assert r["evaluation"]==signature([r["inputs"],r["items"],r["aside"]])
    assert all(r[name]==value for name,value in assess(r["items"],r["aside"]).items())
    steps=r["trace"]
    if level=="frozen":
        assert not steps and r["final"]==r["initial"]
        oldtable=get(before.folder(h,i)/"result.json")["tables"][COU+"_"+k]
        for name in cases.base.PANELS:
            assert r["items"][name]==oldtable[name]
        prior=get(fit.folder(h,i,k,COU)/"result.json")["panels"]["aside"]["rendered"]["items"]
        assert prior==r["aside"]
    else:
        assert len(steps)==cases.STEPS and r["final"]!=r["initial"]
        assert c["course"][level]["pieces"]==sum(t["pieces"] for t in steps)
        for n,t in enumerate(steps,1):
            assert n==t["step"] and all(math.isfinite(z) for z in t.values())
        assert r["weights"]==sha(p/(level+".pt"))
    return r


def receipt(p):
    return dict(result=sha(p/"result.json"),decisions=signature(read(p/"result.json")["decisions"]),
           records=len(cases.LEVELS)*(334*len(MODES)+432))


def finish(h,p,i,k,get=read):
    checked=[validate_one(h,p,i,k,u,get) for u in cases.LEVELS]
    assert len({signature(v["inputs"]) for v in checked})==1
    final=cases.decision({z["level"]:z["decision"] for z in checked})
    return dict(settings=sha(p/"settings.json"),decisions=final,
                records={name:sha(p/(name+".json")) for name in cases.LEVELS})


def run(h,i,k,phase):
    assert phase in ("first","again") and sys.flags.isolated and not sys.flags.optimize
    fit.init(i)
    again=phase=="again"
    start=time.monotonic()
    p=folder(h,i,k)
    p.mkdir(exist_ok=True)
    if again:
        assert (p/"result.json").exists()
    port=fit.keys(h)
    x,y,plan=deck(port,i)
    c=config(h,i,k,plan)
    keep(p/"settings.json",c)
    world=material(h,i,port)
    elapsed={}
    for level in (cases.LEVELS[::-1] if again else cases.LEVELS):
        loc=p/(level+".json")
        if not again and loc.exists():
            validate_one(h,p,i,k,level)
            continue
        now=time.monotonic()
        fit.init(i)
        net=fit.load(h,i,k,COU)
        parent=fit.fingerprint(net.state_dict())
        assert parent==c["parent"]["origin"]
        trace=[]
        proof={}
        if level!="frozen":
            trace=learn(net,x[cases.LESSONS.index(level)],y)
            path=p/(level+".pt")
            if not path.exists():
                assert not again
                with path.open("xb") as f:
                    torch.save(net.state_dict(),f)
            saved=torch.load(path,weights_only=True,map_location="cpu")
            assert fit.fingerprint(saved)==fit.fingerprint(net.state_dict())
            proof=dict(weights=sha(path))
        before_fit=fit.fingerprint(net.state_dict())
        doc=exam(world,net,k)
        assert before_fit==fit.fingerprint(net.state_dict())
        result=dict(level=level,seal=sha(p/"settings.json"),initial=parent,final=before_fit,trace=trace,
               evaluation=signature([doc["inputs"],doc["items"],doc["aside"]]),**proof,**doc)
        keep(loc,result)
        assert validate_one(h,p,i,k,level)==result
        elapsed[level]=time.monotonic()-now
        print(i,k,phase,level,result["decision"],flush=True)
    final=finish(h,p,i,k)
    keep(p/"result.json",final)
    if again:
        keep(p/"restart.json",receipt(p))
    if not (p/(phase+".json")).exists():
        store(p/(phase+".json"),dict(times=elapsed,seconds=time.monotonic()-start,seal=sha(p/"result.json")))


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
