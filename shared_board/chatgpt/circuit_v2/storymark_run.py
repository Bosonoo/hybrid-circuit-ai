"""STORYMARK. Continuous visits and forked resumed histories, simulated effects only."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_turn import (w,live,torch,os,np,site,trials,desk,cases,page,room,packed,
          original,restore,ready,turn,gap,post,fork,retrieve,actor,ARMS,ACQUIRE,INK,
          SETTLE,LIMIT,scripts as base_scripts)
from linocut_lesson import SUBJECTS
import incharacter_cases as facts

PHASES=("write","rewrite","read","reread")
STOPS=("carry","same","erased","swap","occlude","window","opposite","blank","cancel","hold","name")
ORDER=tuple((g,j)for g in trials.SERIES for j in range(4))


def scripts():
    return {**base_scripts(),"storymark_run":w.digest(Path(__file__))}


def signed(root,key,value,reverse):
    p=root/(key+".json")
    if reverse or p.exists():assert w.read(p)==value
    else:w.write(p,value)
    return w.digest(p)


def subjects(z):
    words=facts.words(z["sent"])
    return [i for i,x in enumerate(SUBJECTS)if x in words]


def data(arm,k,atlas):
    path=arm/("story%02d"%k)
    item=w.read(path.with_suffix(".json"))
    assert item["seed"]in (1,2,3)and item["case"]==k
    f=path.with_suffix(".npz")
    assert w.digest(f)==item["seal"]
    with np.load(f,allow_pickle=False)as bag:arr=dict(bag)
    assert original.stamp(arr)==item["origin"]
    _,_,log=restore(arr,atlas)
    assert item["logs"]==log
    return arr,log


def prefix(net,pair,atlas,face,task,k,root,i,reverse):
    s,p,log=fork(net,pair,atlas,face,task,reverse)
    z=packed(s,p,log)
    stamp=original.stamp(z)
    key="story%02d"%k
    path=root/(key+".npz")
    if not reverse and not path.exists():
        with path.open("xb")as f:np.savez(f,**z)
    with np.load(path,allow_pickle=False)as obj:arr=dict(obj)
    assert original.stamp(arr)==stamp
    x,y,old=restore(arr,atlas)
    assert old==log and np.array_equal(y.frame(),p.frame())
    record=dict(seed=i,case=k,plan=w.stamp(task),seal=w.digest(path),origin=stamp,logs=log,
                elapsed=s.core.elapsed,proceed=int(len(log)==3 and ready(s,p)))
    return signed(root,key,record,reverse),s.core.elapsed


def donors(book):
    # Examiner-only. The actor receives the swapped contact values, never a target.
    own=[subjects(log[2])if len(log)==3 else []for arr,log in book]
    out=[]
    for i in range(8):
        peers=[(i+j)%8 for j in range(1,8)]
        different=[j for j in peers if len(own[j])==1 and own[i]!=own[j]]
        out.append((different or peers)[0])
    return out


def lastturn(net,s,p,atlas,face,task,msg,reverse,mode="carry",cancel=False,leaf=None):
    s=gap(net,s,p)
    cfg,_=page(atlas,face,task,3)
    post(p,atlas,cfg,msg)
    if leaf is not None:p.leaf=leaf
    return turn(net,s,p,atlas,mode,cancel,reverse)


def branch(net,atlas,face,task,k,root,i,reverse,book,donor):
    group,j=ORDER[k]
    saved,log=book[k]
    other,replies=book[donor]
    copy,_,_=restore(other,atlas)
    req,hold,ask=cases.prompts(group,j)
    key="views%02d"%k
    preview=original.stamp(saved)
    item=dict(origin=preview,case=k,seed=i,donor=donor,peer=original.stamp(other),results={})
    steps=0
    init,desk0,_=restore(saved,atlas)
    if len(log)<3 or not ready(init,desk0):
        item["failure"]="prefix"
        return signed(root,key,item,reverse),steps
    vis=log[2]["sent"][:224]
    given=replies[2]["sent"][:224]if len(replies)==3 else ""
    for arm in STOPS[::-1]if reverse else STOPS:
        state,p,_=restore(saved,atlas)
        if arm=="erased":state=state._replace(words=net.contacts.initial())
        if arm=="swap":state=state._replace(words=copy.words)
        if arm=="same":state=state._replace(words=init.words)
        msg=hold if arm=="hold"else ask if arm=="name"else req
        route="short"if arm in ("window","opposite","blank")else"carry"
        leaf=""if arm in ("occlude","blank")else given if arm=="opposite"else None
        s,p,v=lastturn(net,state,p,atlas,face,task,msg,reverse,route,arm=="cancel",leaf)
        item["results"][arm]=v
        steps+=v["elapsed"]
        if arm=="carry"and ready(s,p):
            u,q,out=lastturn(net,s,p,atlas,face,task,ask,reverse)
            steps+=out["elapsed"]
            item["results"]["return"]=out
    observations=item["results"]
    assert observations["carry"]==observations["same"]
    assert observations["carry"]["chart"]==observations["swap"]["chart"]==observations["erased"]["chart"]
    if log[2]["submitted"]:assert observations["carry"]["chart"]==w.stamp(vis)
    assert original.stamp(saved)==preview
    return signed(root,key,item,reverse),steps


def run(h,i,a,stage):
    assert sys.flags.isolated and not sys.flags.optimize and h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    assert i in (1,2,3)and a in ARMS and stage in PHASES
    start=monotonic()
    room(h)
    root=site(h,i,a)
    net,pair,rec=retrieve(h,i,a)
    atlas,finger=desk.surface.atlas(h)
    first=stage in PHASES[:2]
    rev=stage in ("rewrite","reread")
    face=rec["face"]
    plan=[trials.panels(g)[j]for g,j in ORDER]
    proof=dict(seed=i,gate=a,files=scripts(),receipt=w.digest(root/"assembled.json"),policy=rec["policy"],
               desk=w.stamp(plan),forms=w.stamp([cases.prompts(*k)for k in ORDER]),atlas=finger,
               limits=[LIMIT,ACQUIRE,INK,SETTLE],orders=list(STOPS),face=face,records={})
    if not first:
        initial=w.read(root/"write.json")["proof"]
        assert initial==w.read(root/"rewrite.json")["proof"]and initial["files"]==scripts()
        proof["prefix"]=w.stamp(initial)
        book=[data(root,k,atlas)for k in range(8)]
        for k in range(8):assert initial["records"][str(k)]==w.digest(root/("story%02d.json"%k))
        donor=donors(book)
    cost={}
    ticks=0
    for k in reversed(range(8))if rev else range(8):
        room(h)
        now=monotonic()
        if first:seal,n=prefix(net,pair,atlas,face,plan[k],k,root,i,rev)
        else:seal,n=branch(net,atlas,face,plan[k],k,root,i,rev,book,donor[k])
        proof["records"][str(k)]=seal
        ticks+=n
        cost[str(k)]=monotonic()-now
        print("STORYMARK",i,a,stage,k,n,round(cost[str(k)],1),flush=True)
    p=root/(stage+".json")
    if rev:assert proof==w.read(root/("write.json"if first else "read.json"))["proof"]
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,ticks=ticks,cost=cost,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
