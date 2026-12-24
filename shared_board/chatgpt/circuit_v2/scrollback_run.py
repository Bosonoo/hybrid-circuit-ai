"""An actual keyboard interruption followed by an actual application navigation test."""
from pathlib import Path
from time import monotonic
from hashlib import sha256
import sys
import os
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scrollback_fit as fit
import scrollback_turn as turn
import storymark_run as author
from storymark_turn import gap,post,panel,ready,page,restore,packed,follow,w,desk,original,room
from scrollback_cell import ARMS
from scrollback_world import Desk

PHASES=("prime","again","exam","repeat")
STOPS=("now","erase","delayed","copy","closed","blank","swapped","hold","cancel")


def scripts():
    return {**author.scripts(),**fit.files(),**{n:w.digest(Path(__file__).with_name(n+".py"))
         for n in ("scrollback_run","scrollback_world","scrollback_actor","scrollback_turn")}}


def site(h,i,a=None):
    root=fit.place(h,i)
    return root if a is None else root/a


def create(h,i,a):
    arm=author.site(h,i,"rc")
    rec=w.read(arm/"write.json")["proof"]
    assert w.read(arm/"rewrite.json")["proof"]==rec and rec["files"]==author.scripts()
    assert all(rec["records"][str(k)]==w.digest(arm/("story%02d.json"%k))for k in range(8))
    net,_,info=author.retrieve(h,i,"rc")
    net.compass,weights=fit.load(h,i,a)
    assert weights["decoder"]==info["parts"]["gate.f32"]
    assert weights["models"][a]["after"]==sha256(fit.weights(net.compass)).hexdigest()
    index=dict(seed=i,arm=a,files=scripts(),original=w.stamp(rec),prior=info["policy"],face=info["face"],
               routing=w.stamp(weights),consult=weights["models"][a]["after"])
    index["bundle"]=w.stamp(index)
    return net,index


def greet(net,atlas,face,task,save,k,p,rev):
    s,env,log=restore(save,atlas)
    if len(log)==3 and ready(s,env):
        g=task["posts"][1][0]
        assert task["posts"][1][1]=="hello"
        s,env,z=follow(net,s,env,atlas,face,task,g,reverse=rev)
        log.append(z)
    arr=packed(s,env,log)
    name="pause%02d"%k
    path=p/(name+".npz")
    seal=original.stamp(arr)
    if not rev and not path.exists():
        with path.open("xb")as f:np.savez(f,**arr)
    with np.load(path,allow_pickle=False)as stream:copy=dict(stream)
    assert original.stamp(copy)==seal
    u,q,v=restore(copy,atlas)
    assert np.array_equal(q.frame(),env.frame())and v==log
    item=dict(case=k,before=original.stamp(save),after=seal,inputs=w.digest(path),
              proceed=int(len(log)==4 and ready(s,env)),logs=v[3:])
    return author.signed(p,name,item,rev),s.core.elapsed-int(save["edge"][0])


def paused(root,k,save,atlas,proof):
    name="pause%02d"%k
    src=root/(name+".json")
    assert proof["records"][str(k)]==w.digest(src)
    item=w.read(src)
    file=root/(name+".npz")
    assert w.digest(file)==item["inputs"]and original.stamp(save)==item["before"]
    with np.load(file,allow_pickle=False)as bag:arr=dict(bag)
    s,p,rows=restore(arr,atlas)
    assert original.stamp(arr)==item["after"]and rows[3:]==item["logs"]
    return arr,rows


def show(net,atlas,face,task,req,arr,branch,alt,reverse):
    state,p,rows=restore(arr,atlas)
    if len(rows)!=(3 if branch in ("now","erase")else 4)or not ready(state,p):return None
    if branch=="erase":state=state._replace(words=net.contacts.initial())
    state=gap(net,state,p)
    cfg,_=page(atlas,face,task,3)
    post(p,atlas,cfg,req)
    ui=Desk.rebuild(p.transfer(),atlas)
    raw=[(j,z["sent"])for j,z in enumerate(rows)if z["submitted"]]
    books=[alt if branch=="swapped"and j==2 else text for j,text in reversed(raw)]
    if branch=="blank":books=[""for t in books]
    ui.show(books,branch!="closed")
    if branch not in ("blank","swapped"):assert p.leaf==ui.leaf
    out=turn.runturn(net,state,ui,atlas,branch=="cancel",reverse)[2]
    out["pages"]=[w.stamp(t)for t in books]
    out["lengths"]=[len(t)for t in books]
    return out


def branch(net,atlas,face,task,p,i,k,rev,book,donor,old):
    arr,log=book[k]
    after,words=old
    other,replies=book[donor]
    req,hold,_=author.cases.prompts(*author.ORDER[k])
    start=dict(seed=i,case=k,origin=original.stamp(arr),pause=original.stamp(after),
               donor=donor,peer=original.stamp(other),results={})
    alt=replies[2]["sent"]if len(replies)==3 and replies[2]["submitted"]else ""
    ticks=0
    for action in reversed(STOPS)if rev else STOPS:
        first=action in ("now","erase")
        val=show(net,atlas,face,task,hold if action=="hold"else req,arr if first else after,action,alt,rev)
        if val is not None:
            start["results"][action]=val
            ticks+=val["elapsed"]
    data=start["results"]
    if "delayed"in data:assert data["delayed"]==data["copy"]
    assert original.stamp(arr)==start["origin"]and original.stamp(after)==start["pause"]
    return author.signed(p,"click%02d"%k,start,rev),ticks


def run(h,i,a,stage):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and sys.flags.isolated and not sys.flags.optimize
    assert i in (1,2,3)and a in ARMS and stage in PHASES
    room(h)
    t=monotonic()
    prime=stage in PHASES[:2]
    rev=stage in PHASES[1::2]
    assert not prime or a=="rc"
    root=site(h,i)
    path=site(h,i,None if prime else a)
    path.mkdir(exist_ok=True)
    net,proof=create(h,i,a)
    arm=author.site(h,i,"rc")
    atlas,finger=desk.surface.atlas(h)
    face=proof["face"]
    book=[author.data(arm,k,atlas)for k in range(8)]
    donor=author.donors(book)
    plan=[author.trials.panels(g)[j]for g,j in author.ORDER]
    proof.update(atlas=finger,desk=w.stamp(plan),records={},stops=list(STOPS),limit=turn.BROWSE,
                pen=turn.INK,quiet=turn.SETTLE,limit_text=turn.LIMIT)
    if not prime:
        pr=w.read(root/"prime.json")["proof"]
        assert pr==w.read(root/"again.json")["proof"]and pr["files"]==scripts()
        proof["greet"]=w.stamp(pr)
    ticks=0
    for k in reversed(range(8))if rev else range(8):
        room(h)
        if prime:
            sealed,n=greet(net,atlas,face,plan[k],book[k][0],k,path,rev)
        else:
            old=paused(root,k,book[k][0],atlas,pr)
            sealed,n=branch(net,atlas,face,plan[k],path,i,k,rev,book,donor[k],old)
        proof["records"][str(k)]=sealed
        ticks+=n
        print("SCROLLBACK",i,a,stage,k,n,round(monotonic()-t,2),flush=True)
    out=path/(stage+".json")
    if rev:assert proof==w.read(path/("prime.json"if prime else "exam.json"))["proof"]
    if out.exists():assert w.read(out)["proof"]==proof
    else:w.write(out,dict(proof=proof,ticks=ticks,seconds=monotonic()-t))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
