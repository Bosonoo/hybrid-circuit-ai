"""SUBTEXT. Grade two prior frozen observation sets and an independent wording exam."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_confirm as old
import subtext_fit as train
import subtext_cases as fresh
from subtext_fit import (pin,sha,torch,read,save,setup,guard,place,load,fingerprint,ALL,base,data)
from duologue_confirm import (PANELS,KEYS,choice,v,reference,observe)

PHASES=("confirm","reverse","third","invert")


def readers(h,i):
    models={};marks={}
    for a in ALL:
        net,r=load(h,i,a)
        marks[a]=fingerprint(net.state_dict())
        assert marks[a]==r["rows"][-1]["writer"]
        models[a]=net
    return models,marks


def earlier(h,i):
    d=base.place(h,i)
    a,b=[read(d/(t+".json"))for t in PHASES[:2]]
    q=a["proof"]
    assert q==b["proof"]and pin(q)==a["digest"]==b["digest"]
    assert q["cfg"]["data"]==sha(Path(old.__file__))and q["cfg"]["train"]==pin(base.code())
    return q


def cfg(i,marks,ref):
    assert fresh.trial()==data.TEST
    return dict(seed=i,source=pin(ref),models=marks,test=data.TEST,
             engine=str(torch.__version__),code=sha(Path(__file__)),fit=pin(train.code()))


def replies(models,features,rev):
    answers={}
    for a in v.order(ALL,rev):
        y={}
        for n in v.order(range(4),rev):
            z,mask=features[n]
            y[n]=choice(models[a],(z,None,mask))
        answers[a]=[y[n]for n in range(4)]
    return answers


def previous(h,i,models,ref,rev,t):
    root,parent=reference(h,i)
    assert parent["hash"]==ref["cfg"]["source"]
    original={(r["panel"],r["index"]):r for r in ref["tests"]}
    tests={}
    for p in v.order(PANELS,rev):
        for j in v.order(range(len(KEYS[p])),rev):
            features,record=observe(root,parent,p,j)
            saved=original[p,j]
            assert saved["features"]==record["archive"]and saved["signals"]==record["signals"]
            assert saved["text"]==record["text"]
            y=replies(models,features,rev)
            assert y["equal"]==saved["y"]["equal"]
            tests[p,j]=dict(panel=p,index=j,text=saved["text"],signals=saved["signals"],y=y)
        guard(h,t)
    return [tests[p,j]for p in PANELS for j in range(len(KEYS[p]))]


def independent(h,i,models,rev,t):
    info=data.origin(h,i)
    actor,p=data.fixed(h,i,info)
    tests={}
    for j in v.order(range(len(fresh.KEYS)),rev):
        z=fresh.held(*fresh.KEYS[j])
        features={}
        pieces=padded=0
        for n in v.order(range(4),rev):
            texts=[r[n]for r in z]
            u,r,s=data.extract(actor.author,p,texts)
            if not n and not j:data.verify(actor.author,p,texts,u,r,s)
            assert u[1].sum(1).tolist()==[len(fresh.words(q))for q in texts]
            pieces+=r;padded+=s
            features[n]=u
        tests[j]=dict(panel="third",index=j,text=pin(z),signals=[fingerprint(features[n])for n in range(4)],
                 y=replies(models,features,rev),pieces=pieces,padded=padded)
        if j%6==0:print("SUBTEXT new",i,j,round(time.monotonic()-t,1),flush=True)
        guard(h,t)
    assert data.identity(actor)==info["actor"]
    return [tests[j]for j in range(len(tests))]


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    rev=phase in PHASES[1::2]
    models,marks=readers(h,i)
    ref=earlier(h,i)
    assert marks["equal"]==ref["cfg"]["models"]["equal"]
    info=cfg(i,marks,ref)
    if phase in PHASES[:2]:tests=previous(h,i,models,ref,rev,t)
    else:tests=independent(h,i,models,rev,t)
    assert all(fingerprint(m.state_dict())==marks[a]for a,m in models.items())
    proof=dict(cfg=info,tests=tests)
    if rev:assert read(d/(PHASES[PHASES.index(phase)-1]+".json"))["proof"]==proof
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=proof,stamp=pin(proof),ms=round(1000*(time.monotonic()-t))))
    r=read(dest)
    assert r["proof"]==proof and r["stamp"]==pin(proof)
    guard(h,t)
    print("SUBTEXT",i,phase,r["stamp"],r["ms"],flush=True)


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:run(Path(sys.argv[1]),int(s),sys.argv[2])
