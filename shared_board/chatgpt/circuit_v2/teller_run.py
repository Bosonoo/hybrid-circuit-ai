"""TELLER. Isolate the effect of fitted source parameters at identical incoming states."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import gc,sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_run as house
import treadle_cell as readout
import worksheet_retention as ws
from openhouse_run import setup,t,hear,torch,pin,sha,identity,save,verify,indices
from pilothouse_report import ask,utterance

ROOT="v2teller30"
PAIRS=("pupil","reading")
SIDE=("original","adapted")
TESTS=("native","same","relay","advance","both")
HELD=("facts","account","withdraw")


def room(h,i,a,side):
    assert h.is_dir() and h.resolve()==h and i==1 and a in PAIRS and side in SIDE
    dest=h/ROOT/str(i)/a/side
    assert dest.resolve()==dest and not any((p/".git").exists()for p in (dest,*dest.parents))
    dest.mkdir(parents=True,exist_ok=True)
    return dest


def cost(d,start,total):
    assert max(time.monotonic()-start,total)<3600
    assert shutil.disk_usage(d).free>=17*2**30+1024**2
    assert sum(x.stat().st_size for x in d.iterdir()if x.is_file())<40*2**20


def base(h,i,name):
    f=ws if name=="reading" else house
    d=f.room(h,i,name)
    cfg=verify(d/"model.json")
    assert cfg["arm"]==name and cfg["seed"]==i and cfg["engine"]==str(torch.__version__)
    assert cfg["code"]==sha(Path(f.__file__)) and cfg["parent"]==sha(Path(hear.__file__))
    states={}
    for n in indices("desk"):
        x,y=(house.look(d,cfg,"desk",n,stage)for stage in ("exam","repeat"))
        assert x["proof"]==y["proof"]
        states[n]=x["proof"]["data"]
    return f,cfg,states


def author(h,i,name):
    f,prior,states=base(h,i,name)
    actor,stamp=f.fit.active(h,i,name)
    assert identity(actor)==stamp["model"]
    assert all(prior[k]==v for k,v in stamp.items())
    return actor,stamp,states


def select(net):
    return (net.relay,net.treadle)


def copy_of(pair):
    return tuple({n:w.detach().clone()for n,w in m.named_parameters()}for m in pair)


def assign(pair,values):
    for module,d in zip(pair,values,strict=True):
        assert set(d)==set(dict(module.named_parameters()))
        for key,w in module.named_parameters():
            assert not w.requires_grad and w.shape==d[key].shape and w.dtype==d[key].dtype
            w.copy_(d[key])


@contextmanager
def change(pair,old,new,mode):
    assert mode in TESTS
    target=tuple(new[j]if mode in (label,"both")else old[j]for j,label in enumerate(("relay","advance")))
    try:
        if mode!="native":assign(pair,target)
        yield
    finally:
        if mode!="native":assign(pair,old)


def prepare(h,i,a,side):
    recipient,donor=(("parent",a)if side=="original"else(a,"parent"))
    other,src,_=author(h,i,donor)
    offered=copy_of(select(other.author.net))
    del other,_
    gc.collect()
    actor,ref,old=author(h,i,recipient)
    assert src["original"]==ref["original"]and src["model"]!=ref["model"]
    pair=select(actor.author.net)
    original=copy_of(pair)
    digest=t.fingerprint
    assert all(digest(x)!=digest(y)for x,y in zip(original,offered,strict=True))
    cfg=dict(seed=i,arm=a,side=side,recipient=ref,donor=src,exam=pin(old),runner=sha(Path(__file__)),
          original=list(map(digest,original)),exchange=list(map(digest,offered)),
          count=[sum(w.numel()for w in values.values())for values in original],
          engine=str(torch.__version__))
    return actor,old,(pair,original,offered),cfg


def modes(role):
    assert role in (*HELD,"route","place","story")
    return TESTS if role=="route"else ("native",)if role=="story" else ("native","both")


def apply(author,unit,state,line,parameters,mode):
    unit.samples=[]
    unit.offer=None
    first={}
    original=readout.project
    def listen(base,choice,raw,signals):
        z=original(base,choice,raw,signals)
        # There may be a second projection after prime at the first contact.
        # Keep only the last of those that actually participated in this reply.
        if int(author.clock.x[0,0])==2:
            first.update(raw=raw.clone(),final=z.clone(),choice=choice.clone())
        return z
    with change(*parameters,mode),patch.object(readout,"project",listen):
        z,after,scores=hear.earlier.runline(author,line,state)
    assert unit.offer.item()==z["route"]and len(unit.samples)==len(z["ids"])
    unit.offer=unit.samples=None
    raw,final,choice=(first[k]for k in ("raw","final","choice"))
    allowed=final.masked_fill(~author.allowed,-torch.inf)
    top=allowed[0].topk(2).values
    w=choice[0].softmax(0)
    assert int(raw.argmax())==z["base"][0]and int(choice.argmax())==z["routes"][0]
    assert int(final.argmax())==z["raw"][0] and int(allowed.argmax())==z["ids"][0]
    assert w.shape==(17,) and torch.isfinite(top).all()
    obs=dict(unmixed=t.fingerprint(raw),output=t.fingerprint(final),allocation=t.fingerprint(choice),
         native_share=round(1.e6*float(w[0])),spell_share=round(1.e6*float(w[7])),
         lead=round(1.e6*float(top[0]-top[1])))
    return z,after,scores,obs


def trial(actor,unit,parameters,history,task,reverse):
    state=None
    data=[]
    for (role,line),known in zip(task["turns"],history["history"],strict=True):
        observed={}
        for mode in modes(role)[::(-1 if reverse else 1)]:
            z,after,scores,obs=apply(actor.author,unit,state,line,parameters,mode)
            if mode=="native":
                assert z==known
                nxt=after
            if mode=="same":assert z==known
            for k in ("before","query","order","site","depth","prob","internal","margin","signals","route","quiet"):
                assert z[k]==known[k],k
            assert z["base"][0]==known["base"][0]
            if role=="route":assert hear.earlier.examiner(actor.author,scores,task["endpoint"])==history["checks"][0]
            if role=="route":
                goal=[*actor.author.lex.ids(task["endpoint"]),3]
                n=next((k for k,(a,b)in enumerate(zip(goal,z["ids"]))if a!=b),min(len(goal),len(z["ids"])))
                obs.update(prefix=n,expected=len(goal),early=int(n<len(goal)and z["ids"][n:n+1]==[3]),
                           extra=int(n==len(goal)-1 and z["ids"][n:n+1]not in ([],[3])))
            else:obs.update(prefix=-1,expected=0,early=0,extra=0)
            observed[mode]=dict(answer=z,detail=obs)
        assert all(o["detail"]["unmixed"]==observed["native"]["detail"]["unmixed"]for o in observed.values())
        if role=="route":assert observed["same"]==observed["native"]
        data.append(observed)
        state=nxt
    return data


@torch.no_grad()
def run(h,i,a,side,stage):
    assert stage in ("exam","repeat")
    start=time.monotonic()
    d=room(h,i,a,side)
    cost(d,start,0.)
    actor,prior,params,cfg=prepare(h,i,a,side)
    rev=stage=="repeat"
    total=0.
    done={}
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled") as unit:
        for n in indices("desk")[::(-1 if rev else 1)]:
            cost(d,start,total)
            task=hear.deck(i)[n]
            path=d/f"{stage}_{n}.json"
            before=verify(d/f"exam_{n}.json")if rev else None
            if not path.exists():
                tic=time.monotonic()
                observed=trial(actor,unit,params,prior[n],task,rev)
                proof=dict(source=pin(cfg),n=n,task=pin(task),results=observed)
                if rev:assert proof==before
                save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-tic))
            val=hear.lab.sealed(path)
            data=val["proof"]
            if rev:assert data==before
            assert (data["source"],data["n"],data["task"])==(pin(cfg),n,pin(task))
            assert all(item["native"]["answer"]==z for item,z in zip(data["results"],prior[n]["history"],strict=True))
            done[str(n)]=val["digest"]
            total+=val["seconds"]
            print("TELLER",i,a,side,stage,n,round(total,1),flush=True)
    assert cfg["recipient"]["model"]==identity(actor)
    cost(d,start,total)
    rec=dict(cfg=cfg,visits=done)
    path=d/(stage+".json")
    if not path.exists():save(path,dict(proof=rec,digest=pin(rec),seconds=total))
    assert verify(path)==rec
    if rev:assert verify(d/"exam.json")==rec
    print("TELLER",a,side,stage,pin(rec),flush=True)


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:6])
