"""AMMETER. Read-only voltage and first-piece measurements on native BARTER replies."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ammeter_math as math
import treadle_cell as output
import barter_exchange as base
from barter_exchange import (trial,fit,exam,hear,t,which,room,verify,torch,free,basis,
                             fingerprint,identity,setup,save,pin,sha,checked)

ROOT="v2ammeter30"


def home(h,i,a):
    assert h.is_dir()and h.resolve()==h and a in trial.ARMS and i in (1,2,3)
    dest=h/ROOT/str(i)/a
    assert dest.resolve()==dest and not any((p/".git").exists()for p in (dest,*dest.parents))
    dest.mkdir(parents=True,exist_ok=True)
    return dest


def budget(d,start,total):
    assert max(time.monotonic()-start,total)<7200
    assert shutil.disk_usage(d).free>17*2**30+1024**2
    assert sum(x.stat().st_size for x in d.iterdir()if x.is_file())<32*2**20


def groups():
    return [(p,j,f)for p in exam.NAMESPACES for j in range(12)for f in (0,1)]


def episodes(p,j,f):
    return [exam.world(p,j,f,v,r)for v,r in math.PAIR]


def trace_file(d,g,stage):
    assert stage in ("exam","repeat")and g in groups()
    name=d/("_".join(map(str,g))+"_"+stage+".json")
    assert name.resolve()==name
    return name


@torch.no_grad()
def watch(author,state,message):
    record={}
    def layer_start(key):
        def hook(layer,args):
            if int(author.clock.x[0,0])==2:
                h=args[0]
                assert tuple(h.shape)==(1,1,640)and key not in record
                assert h.isfinite().all()
                record[key]=h[0,0].clone()
        return hook
    origin=output.project
    def listen(model,choice,raw,current):
        y=origin(model,choice,raw,current)
        if int(author.clock.x[0,0])==2:
            # The author's own prime can cause a second projection at contact.
            record.update(raw=raw[0].clone(),mixed=y[0].clone())
        return y
    layers=author.net.writer.base.layers
    with ExitStack()as active:
        active.enter_context(patch.object(output,"project",listen))
        for j in (3,7,12):
            active.enter_context(layers[j-1].register_forward_pre_hook(layer_start("layer"+str(j))))
        answer,_=free(author,message,state,32)
    assert set(record)=={*math.SITES[:3],*math.SCORES}
    assert int(record["raw"].argmax())==answer["solo"][0]
    assert int(record["mixed"].argmax())==answer["attempt"][0]
    assert int(record["mixed"].masked_fill(~author.allowed,-torch.inf).argmax())==answer["ids"][0]
    return answer,record


def read(answer,rec,author,u,w,U,X):
    wanted,other=[author.lex.ids(u["answers"][5+j])[0]for j in (w,1-w)]
    assert wanted!=other and all(bool(author.allowed[i])for i in (wanted,other))
    first=answer["ids"][0]
    observed=dict(case=pin(u),answer=pin(answer),desired=pin(wanted),opposing=pin(other),first=pin(first),
                  start=int(first==wanted),logit=pin([fingerprint(rec[k])for k in sorted(rec)]))
    for tag in math.SCORES:
        scores=rec[tag]
        win=int(scores.argmax())
        assert tuple(scores.shape)==(4096,)and scores.isfinite().all()
        details=math.pressure(float(scores[wanted]),float(scores[other]),float(scores.max()),
                              win==wanted,win==other)
        observed.update({tag+"_"+k:y for k,y in details.items()})
    rec["basis"]=rec["layer7"]@U
    rec["unrelated"]=rec["layer7"]@X
    return observed,{k:rec[k].tolist()for k in math.SITES}


def measure(author,book,cfg,U,X,group,reverse):
    sample={}
    signs={}
    for u in episodes(*group)[::(-1 if reverse else 1)]:
        data,state=checked(book,cfg,u)
        for w in ((1,0)if reverse else (0,1)):
            kind=("left","right")[w]
            answer,rec=watch(author,state,exam.messages(u)[kind])
            assert data["log"][kind]==answer
            key=u["voice"],u["rev"],w
            sample[key],signs[key]=read(answer,rec,author,u,w,U,X)
    assert len(sample)==8
    currents={}
    for tag in math.SITES:
        currents[tag]=math.signal(*[{(r,w):signs[v,r,w][tag] for r,w in math.PAIR} for v in (0,1)])
    return dict(answers=[sample[k]for k in sorted(sample)],signals=currents)


def run(h,i,a,stage):
    start=time.monotonic()
    d=home(h,i,a)
    budget(d,start,0)
    if a=="balanced":
        actor,desc=fit.continuing(h,i)
        U=basis(i)
    else:
        actor,desc,U=fit.active(h,i,a,diagnostic=True)
    X=basis(i,1)
    original=room(h,i,a)
    cfg,meta=base.settings(h,i,a,actor,desc,U,X)
    meta.update(reader=sha(Path(__file__)),math=sha(Path(math.__file__)))
    entry=d/"setup.json"
    if not entry.exists():
        assert stage=="exam"
        save(entry,dict(proof=meta,digest=pin(meta),seconds=time.monotonic()-start))
    assert verify(entry)==meta
    reverse=stage=="repeat"
    index={}
    elapsed=0.
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        for group in groups()[::(-1 if reverse else 1)]:
            path=trace_file(d,group,stage)
            budget(d,start,elapsed)
            if not path.is_file():
                tic=time.monotonic()
                record=measure(actor.author,original,cfg,U,X,group,reverse)
                proof=dict(meta=pin(meta),group=list(group),data=record)
                if reverse:assert verify(trace_file(d,group,"exam"))==proof
                save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-tic))
            record=hear.lab.sealed(path)
            proof=record["proof"]
            assert proof["meta"]==pin(meta)and proof["group"]==list(group)
            if reverse:assert verify(trace_file(d,group,"exam"))==proof
            elapsed+=record["seconds"]
            index["/".join(map(str,group))]=pin(proof)
            if len(index)==1 or len(index)%4==0:print("AMMETER",i,a,stage,len(index),round(elapsed,1),flush=True)
    budget(d,start,elapsed)
    assert identity(actor)==meta["model"] and len(index)==48
    final=d/(stage+".json")
    if not final.exists():save(final,dict(proof=index,digest=pin(index),seconds=elapsed))
    assert verify(final)==index
    if reverse:assert verify(d/"exam.json")==index


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
