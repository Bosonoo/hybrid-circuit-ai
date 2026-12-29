"""BARTER. Diagnostic intervention on the first free answer voltage only. Synthetic histories."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_run as trial
from barter_run import (fit,exam,which,look,room,files,verify,sha,torch,save,t,hear,identity,setup,pin)
from barter_teach import replace,basis,DEPTH
from worksheet_run import free
from worksheet_intake import fingerprint

KINDS=("left","amount")
MODES=("self","same","opposite","other")


def place(h,i,a):
    assert a in ("swap","random","fork")
    d=fit.folder(h,i)/a/"examiner"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def name(d,u,stage):
    assert stage in ("exam","repeat")
    file=d/("_".join(map(str,which(u)))+"_"+stage+".json")
    assert file.resolve()==file
    return file


def checked(d,cfg,r):
    original,repeated=[look(d,cfg,r,phase)for phase in ("exam","repeat")]
    assert original["proof"]==repeated["proof"]
    data=original["proof"]["data"]
    state=hear.lab.verified(files(d,r,"state"),data["saved"],1024*1024)
    assert fingerprint(state)==data["log"]["silent"]["after"]
    return data,state


@torch.no_grad()
def ask(author,state,question,U=None,peer=None):
    log={}
    def on_contact(layer,args):
        # A single pass sees the author's own token 2. All incoming question,
        # later spelling and stop contacts continue normally.
        if int(author.clock.x[0,0])!=2:return
        h,previous,reset=args
        assert not log and tuple(h.shape)==(1,1,640)
        current=h[0].clone()
        log["before"]=current
        if peer is None:
            assert U is None
            log["after"]=current
            return
        moved=replace(current,peer,U)
        assert torch.isfinite(moved).all()
        log["after"]=moved
        return moved.unsqueeze(0),previous,reset
    layer=author.net.writer.base.layers[DEPTH]
    key=layer.register_forward_pre_hook(on_contact)
    try:result,_=free(author,question,state,32)
    finally:key.remove()
    return result,log["before"],log["after"]


def row(answer,pre,post,sender):
    return dict(answer=answer,before=fingerprint(pre),after=fingerprint(post),other=fingerprint(sender),
                difference=round(1.e8*float((post-pre).norm())))


@torch.no_grad()
def block(author,book,cfg,sites,U,X):
    capture={}
    proof={}
    for r in sites:
        data,state=checked(book,cfg,r)
        for k in KINDS:
            request=exam.messages(r)[k]
            reply,u,_=ask(author,state,request)
            assert reply==data["log"][k]
            capture[which(r),k]=reply,u,state
    for r in sites:
        log={}
        for k in KINDS:
            reply,own,state=capture[which(r),k]
            request=exam.messages(r)[k]
            part={}
            for condition in MODES:
                sender=r if condition=="self"else exam.partner(r,int(condition!="same"))
                peer=capture[which(sender),k][1]
                result,before,after=ask(author,state,request,X if condition=="other"else U,peer)
                assert torch.equal(own,before)
                if condition=="self":assert torch.equal(before,after) and reply==result
                part[condition]=row(result,before,after,peer)
            log[k]=part
        proof[which(r)]=log
    return proof


def settings(h,i,a,actor,desc,U,X):
    book=room(h,i,a)
    cfg=verify(book/"model.json")
    assert all(cfg[k]==v for k,v in desc.items())
    assert cfg["deck"]==exam.audit()==fit.feed.STAMP and cfg["runner"]==sha(Path(trial.__file__))
    assert identity(actor)==desc["model"]
    original=verify(book/"exam.json")
    assert verify(book/"repeat.json")==original and len(original)==192
    return cfg,dict(seed=i,arm=a,model=desc["model"],source=pin(cfg),replay=pin(original),
                    basis=fingerprint(U),unrelated=fingerprint(X),examiner=sha(Path(__file__)),site=DEPTH)


def run(h,i,a,stage):
    start=time.monotonic()
    d=place(h,i,a)
    trial.guard(d,start,0)
    actor,desc,U=fit.active(h,i,a,diagnostic=True)
    X=basis(i,1)
    book=room(h,i,a)
    cfg,m=settings(h,i,a,actor,desc,U,X)
    receipt=d/"metadata.json"
    if not receipt.is_file():
        assert stage=="exam"
        save(receipt,dict(proof=m,digest=pin(m),seconds=time.monotonic()-start))
    assert verify(receipt)==m
    reverse=stage=="repeat"
    stories=exam.all_cases()[::(-1 if reverse else 1)]
    index={}
    total=0.
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        for p in range(0,len(stories),16):
            group=stories[p:p+16]
            assert len(group)==16
            code={}
            if not all(name(d,u,stage).is_file()for u in group):
                tic=time.monotonic()
                code=block(actor.author,book,cfg,group,U,X)
                clock=time.monotonic()-tic
            for u in group:
                path=name(d,u,stage)
                if which(u)in code:
                    proof=dict(meta=pin(m),case=pin(u),data=code[which(u)])
                    if reverse:assert verify(name(d,u,"exam"))==proof
                    if not path.exists():
                        save(path,dict(proof=proof,digest=pin(proof),seconds=clock/len(group)))
                    assert verify(path)==proof
                obj=hear.lab.sealed(path)
                total+=obj["seconds"]
                trial.guard(d,start,total)
                assert obj["proof"]["case"]==pin(u)and obj["proof"]["meta"]==pin(m)
                if reverse:assert verify(name(d,u,"exam"))==obj["proof"]
                index["/".join(map(str,which(u)))]=obj["digest"]
            print("BARTER interchange",i,a,stage,len(index),round(total,2),flush=True)
    assert len(index)==192 and identity(actor)==desc["model"]
    seal=d/(stage+".json")
    if not seal.exists():save(seal,dict(proof=index,digest=pin(index),seconds=total))
    assert verify(seal)==index
    if reverse:assert verify(d/"exam.json")==index


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
