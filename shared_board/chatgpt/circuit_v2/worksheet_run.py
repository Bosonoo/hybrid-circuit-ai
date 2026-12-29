"""WORKSHEET. Unassisted replies and independent questions from an unchanged post-account state."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_train as fit
from worksheet_train import folder,t,setup,hear,identity,torch,save,verify,sha,pin,exam
from worksheet_intake import fingerprint

ARMS=("parent",*fit.teach.ARMS)


def room(h,i,a):
    assert a in ARMS
    d=folder(h,i)/a/"answers"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,start,total):
    assert max(total,time.monotonic()-start)<7200 and shutil.disk_usage(d).free>17*2**30+4*2**20


def which(r):
    return (r["panel"],r["j"],r["rev"])


def files(d,r,stage):
    assert stage in ("exam","repeat","state")
    p,j,k=which(r)
    assert p in exam.LEVELS and j in range(12) and k in (0,1)
    q=d/(f"{p}_{j}_{k}_{stage}"+(".pt"if stage=="state"else".json"))
    assert q.resolve()==q
    return q


def prompts(r):
    view=dict(zip(("silent",*exam.KEYS),r["questions"],strict=True))
    p=r["panel"]
    if p in exam.LEVELS[:5]:view["math"]=r["math"]
    if p=="imagined":view["whatif"]=r["whatif"]
    if p=="both":view["tell"]=r["tell"]
    return view


def free(author,message,old,limit):
    author.surface.parse(message)
    start=None if old is None else fingerprint(old)
    sample,nxt=author.say([message],old,limit=limit)
    assert old is None or fingerprint(old)==start
    assert nxt[1].shape==(1,64,320) and all(x.isfinite().all()for x in nxt)
    tape=sample["tape"]
    ids=tape["ids"][0]
    text=author.lex.decode(ids)
    raw=sample["attempt"][0]
    first=sample["solo"][0]
    assert 0<len(ids)==len(raw)==len(first)<=limit and (ids[-1]==3 or len(ids)==limit)
    assert (3 in ids)==(ids[-1]==3)
    bad=tape["bad"][0]
    assert bad==sum(x!=y for x,y in zip(raw,ids,strict=True))
    order,_,_,_,_,_,_,_,gate,route=author.sample
    # Observations only. Nothing from this receipt is fed back as a decision.
    result=dict(query=pin(message),before=start,after=fingerprint(nxt),ids=ids,attempt=raw,
          solo=first,routes=sample["routes"][0],text=text,bad=bad,ended=ids[-1]==3,
          order=order.argmax(1).item(),quiet=gate.item(),route=route.item(),receipt=pin(sample))
    return result,nxt


def take(author,view,file,old=None):
    silent,state=free(author,view["silent"],None,32)
    stamp,reloaded=hear.lab.restore(file,state,old)
    log={"silent":silent}
    other=[k for k in view if k!="silent"]
    if old is not None:
        state=reloaded
        other.reverse()
    for key in other:
        memory=None if key=="math"else state
        log[key],_=free(author,view[key],memory,128 if key=="tell"else 32)
    assert fingerprint(state)==silent["after"]
    return dict(saved=stamp,log=log)


def look(d,cfg,r,stage):
    rec=hear.lab.sealed(files(d,r,stage))
    z=rec["proof"]
    assert z["source"]==pin(cfg) and z["case"]==pin(r)
    assert sha(files(d,r,"state"))==z["data"]["saved"]
    entries=z["data"]["log"]
    view=prompts(r)
    assert set(view)==set(entries)
    for k,message in view.items():
        x=entries[k]
        assert x["query"]==pin(message)
        assert x["before"]==(None if k in ("math","silent")else entries["silent"]["after"])
        assert len(x["ids"])==len(x["attempt"])==len(x["solo"])<=(128 if k=="tell"else 32)
        assert x["bad"]==sum(a!=b for a,b in zip(x["attempt"],x["ids"],strict=True))
        assert x["ended"]==(3 in x["ids"])
    assert 0<rec["seconds"]<7200
    return rec


@torch.no_grad()
def run(h,i,a,stage):
    assert stage in ("exam","repeat") and exam.audit()==fit.STAMP
    d=room(h,i,a)
    start=time.monotonic()
    total=0.
    guard(d,start,total)
    actor,base=fit.active(h,i,a)
    cfg=dict(**base,seed=i,arm=a,deck=fit.STAMP,runner=sha(Path(__file__)),
             engine=str(torch.__version__),interface=sha(Path(t.__file__)))
    stamp=d/"model.json"
    if not stamp.exists():
        assert stage=="exam"
        save(stamp,dict(digest=pin(cfg),proof=cfg,seconds=time.monotonic()-start))
    assert verify(stamp)==cfg
    reverse=stage=="repeat"
    results={}
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        for n,r in enumerate(exam.trials()[::(-1 if reverse else 1)]):
            guard(d,start,total)
            file=files(d,r,stage)
            prior=look(d,cfg,r,"exam")["proof"] if reverse else None
            if not file.exists():
                tic=time.monotonic()
                old=prior["data"]["saved"] if reverse else None
                data=take(actor.author,prompts(r),files(d,r,"state"),old)
                proof=dict(source=pin(cfg),case=pin(r),data=data)
                if reverse:assert proof==prior
                save(file,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-tic))
            rec=look(d,cfg,r,stage)
            if reverse:assert rec["proof"]==prior
            results["/".join(map(str,which(r)))]=rec["digest"]
            total+=rec["seconds"]
            if n==0 or n%12==11:
                print("WORKSHEET",i,a,stage,n+1,r["panel"],round(total,1),flush=True)
    assert identity(actor)==cfg["model"] and len(results)==192
    guard(d,start,total)
    seal=d/(stage+".json")
    if not seal.exists():
        save(seal,dict(digest=pin(results),proof=results,seconds=total))
    assert verify(seal)==results
    if reverse:assert verify(d/"exam.json")==results
    print("WORKSHEET",i,a,stage,"verified",pin(results),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
