"""HANGTAGR. Check applied reads with learned attention and links only."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtagr_fit as learn
from hangtagr_fit import (base,torch,pin,read,save,sha,c,fingerprint)
from hangtag_run import (fit,order,previous,contact,yes,decode,positions,inputs,rows)
from ballotbox_live import BRANCH,IDS,prompt

ARMS=("guide","positive","relative","start","edges")


def code():
    return dict(train=pin(learn.code()),run=sha(Path(__file__)))


def place(h,i,a):
    assert a in ARMS
    return learn.place(h,i)/a


def reference(h,i):
    p=base.folder(h,i)
    rec,=[r for r in rows("runs","hangtag")if r["seed"]==i]
    left=read(p/"exam.json")
    right=read(p/"repeat.json")
    assert rec["exam"]==left["stamp"]==right["stamp"]==pin(left["proof"])
    assert rec["repeat"]==sha(p/"repeat.json")and right["proof"]==left["proof"]
    assert left["proof"]["cfg"]["code"]==base.code()
    return pin(rec)


def patch(h,i,a,start):
    assert a in ARMS
    if a=="guide":return start
    arm="positive"if a=="positive"else "relative"
    trained,end=learn.load(h,i,arm)
    assert fingerprint(start.state_dict())==end["cfg"]["first"]
    if a in learn.ARMS:return trained
    partial=copy.deepcopy(start)
    subset=slice(0,1)if a=="start"else slice(1,None)
    for w,v in zip(partial.posts.parameters(),trained.posts.parameters(),strict=True):
        w[subset].copy_(v[subset])
    return partial.eval().requires_grad_(False)


def one(stack,before,account,t):
    q=[prompt(j,*t)for j in IDS]
    s=stack[2]
    now,after=contact(stack,[text for text,y in q],before)
    _,focus,_,sites,_,read0,_,returned=now[-1]
    command=now[5][0].argmax(1)
    exact=decode(s,now[1][0])
    roles=[v[6][0]for v in account]
    other=[v[6][1]for v in account]
    live=yes(s,exact,roles)
    raw=yes(s,decode(s,returned),roles).all(1)
    opposite=yes(s,exact,other).all(1)
    # Only here, after all voltages and decisions, grade the two selected positions.
    table=[]
    for j,(item,(text,y))in enumerate(zip(account,q,strict=True)):
        source=positions(item)
        assert text.startswith(source[0]+" ")
        table.append(dict(j=j,case=IDS[j],wording=t[0],test=t[1],order=t[2],prompt=pin((text,)),
            target=y,roleid=int(command[j]),opened=int(read0[j,0]>0.),top=int(focus[j].argmax()==source[3]),
            address=int(sites[j].argmax()==source[2]),raw=int(raw[j]),opposite=int(opposite[j]),
            contact=int(live[j,0]),person=int(live[j,1]),place=int(live[j,2]),internal=int(live[j].all())))
    return dict(items=table,after=fingerprint(after),values=fingerprint(now[1]))


@torch.no_grad()
def run(h,i,source,meta,arm,phase):
    assert phase in ("exam","repeat")and c.validate()==fit.DECK
    start=time.monotonic()
    learn.check(h,start)
    reference_hash=reference(h,i)
    stack=(*source[:3],patch(h,i,arm,source[3]))
    reader=stack[-1]
    assert learn.fixed(reader)==learn.fixed(source[3])
    assert not any(p.requires_grad for p in reader.parameters())
    path=place(h,i,arm)
    assert path==path.resolve()
    path.mkdir(exist_ok=True,parents=True)
    target=path/(phase+".json")
    cfg=dict(seed=i,arm=arm,source=meta,ref=reference_hash,model=fingerprint(reader.state_dict()),
             code=code(),deck=fit.DECK,engine=str(torch.__version__))
    if target.exists():
        x=read(target)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        return
    account=[c.deck()[j]for j in IDS]
    _,before=contact(stack,[z[5]for z in account])
    held=fingerprint(before)
    reverse=phase=="repeat"
    data={t:one(stack,before,account,t)for t in order(BRANCH,reverse)}
    assert fingerprint(before)==held
    old=previous.regression(stack,reverse)
    panels=[(p,j)for p in c.TRIALS for j in range(0,96,24)]
    trials={k:previous.trace(stack,c.deck()[k[1]:k[1]+24],k[0],"both")for k in order(panels,reverse)}
    proof=dict(cfg=cfg,before=held,previous=old,items=[data[t]for t in BRANCH],standard=[trials[k]for k in panels])
    assert cfg["model"]==fingerprint(reader.state_dict())
    if reverse:assert proof==read(path/"exam.json")["proof"]
    learn.check(h,start)
    stamp=pin(proof)
    save(target,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    print("HANGTAGR",phase,i,arm,stamp[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for s in sys.argv[4:]:
        value=int(s)
        stack,meta=inputs(h,out,value)
        for name in order(ARMS,sys.argv[3]=="repeat"):run(h,value,stack,meta,name,sys.argv[3])
