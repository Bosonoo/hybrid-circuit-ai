"""Restart STORYMARK's paper branches with lossless JSON point pairs."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_run import (w,live,torch,os,np,site,trials,desk,cases,page,room,packed,original,
    restore,ready,turn,gap,post,fork,retrieve,actor,ARMS,ACQUIRE,INK,SETTLE,LIMIT,
    PHASES,STOPS,ORDER,scripts,data,donors,lastturn,signed as persist)


def codec():
    return w.digest(Path(__file__))


def signed(root,key,value,reverse):
    for r in value["results"].values():
        ink=r["ink"]
        converted=[list(pt)for pt in ink["image"]]
        assert w.stamp(converted)==w.stamp(ink["image"])
        ink["image"]=converted
    return persist(root,key,value,reverse)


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
    assert i in (1,2,3)and a in ARMS and stage in PHASES[2:]
    start=monotonic()
    room(h)
    root=site(h,i,a)
    net,pair,rec=retrieve(h,i,a)
    atlas,finger=desk.surface.atlas(h)
    rev=stage in ("rewrite","reread")
    face=rec["face"]
    plan=[trials.panels(g)[j]for g,j in ORDER]
    proof=dict(seed=i,gate=a,files=scripts(),receipt=w.digest(root/"assembled.json"),policy=rec["policy"],
               desk=w.stamp(plan),forms=w.stamp([cases.prompts(*k)for k in ORDER]),atlas=finger,
               limits=[LIMIT,ACQUIRE,INK,SETTLE],orders=list(STOPS),face=face,records={})
    proof["codec"]=codec()
    if stage in PHASES[2:]:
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
        seal,n=branch(net,atlas,face,plan[k],k,root,i,rev,book,donor[k])
        proof["records"][str(k)]=seal
        ticks+=n
        cost[str(k)]=monotonic()-now
        print("STORYMARK",i,a,stage,k,n,round(cost[str(k)],1),flush=True)
    p=root/(stage+".json")
    if rev:assert proof==w.read(root/"read.json")["proof"]
    if p.exists():assert w.read(p)["proof"]==proof
    else:w.write(p,dict(proof=proof,ticks=ticks,cost=cost,seconds=monotonic()-start))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
