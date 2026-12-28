"""PROSCENIUM. Keep every response including mistakes when changing the task."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_run as earlier
from proscenium_pack import (ARMS,COURSES,DECK,ROOT,TOTAL,folder,guard,load,proof,identity,setup,sim,cases,
    verified,fingerprint,pin,torch,read,save,sha,code as packcode)
PHASES={"opening":("opening",False),"early":("opening",True),
        "returning":("returning",False),"late":("returning",True)}


def code():
    return dict(pack=pin(packcode()),speech=pin(earlier.code()),live=sha(Path(__file__)))


def path(d,c,a,n,reverse=False):
    return d/f"{c}_{a}_{n}_{'repeat'if reverse else 'exam'}.json"


def snapshot(d,c,a,n):
    v=d/f"state_{c}_{a}_{n}.pt"
    assert v.resolve()==v
    return v


def restore(location,live,stamp=None):
    if stamp is None:
        if not location.exists():
            with location.open("xb")as f:torch.save(live,f)
        stamp=sha(location)
    raw=verified(location,stamp,1024*1024)
    assert len(raw)==len(live)and fingerprint(raw)==fingerprint(live)
    assert all(torch.equal(a,b)and a.data_ptr()!=b.data_ptr() for a,b in zip(live,raw,strict=True))
    return stamp,raw


def sealed(location):
    assert location==location.resolve()
    r=read(location)
    assert pin(r["proof"])==r["digest"]
    return r


def session(actor,d,c,a,n,task,prev=None):
    t=None
    history=[]
    checks=[]
    for k,(kind,line)in enumerate(task["turns"]):
        if k==len(task["turns"])-1:
            assert kind=="place"and t is not None
            digest,rev=restore(snapshot(d,c,a,n),t,prev)
            if prev is not None:t=rev
        # Text is the whole input. The examiner never alters the next observation.
        trace,t,scores=earlier.runline(actor.author,line,t)
        history.append(trace)
        if kind=="route":checks.append(earlier.examiner(actor.author,scores,task["endpoint"]))
    assert len(checks)==int(bool(task["key"]))
    return dict(facts=pin(task),history=history,checks=checks,snapshot=digest)


def compare(h,i,c,a,v,x):
    if c!="opening"or x["key"]:return
    d=earlier.folder(h,i)
    r=earlier.sealed(d,a,"old",x["j"])
    old=r["proof"]["data"]
    assert old["task"]==pin(cases.prior.oldvisits(i)[x["j"]])
    assert v["history"]==old["context"]+old["forks"][x["scene"]]


def validated(h,i,c,a):
    d=folder(h,i)
    src=proof(h,i)["cfg"]["parent"]if c=="opening"else proof(h,i)["sha"]
    all_rows=[]
    identity0=set()
    for n,x in enumerate(cases.deck(i)):
        b,r=[sealed(path(d,c,a,n,p))for p in (False,True)]
        z=b["proof"]
        assert z==r["proof"]and z["code"]==code()and z["package"]==src
        assert (z["i"],z["course"],z["arm"],z["n"])==(i,c,a,n)
        u=z["value"]
        assert u["facts"]==pin(x)and u["snapshot"]==sha(snapshot(d,c,a,n))
        assert len(u["history"])==len(x["turns"])
        for q,(_,text)in zip(u["history"],x["turns"],strict=True):assert q["query"]==pin(text)
        assert all(y["reply"]["state"]==w["before"]for y,w in zip(u["history"],u["history"][1:]))
        identity0.add(z["actor"])
        compare(h,i,c,a,u,x)
        all_rows.append(dict(exam=round(1000*b["seconds"]),repeat=round(1000*r["seconds"]),
                      digest=b["digest"],output=u))
    assert len(identity0)==1
    return all_rows,identity0.pop()


@torch.no_grad()
def start(h,i,phase):
    c,rev=PHASES[phase]
    assert cases.audit(i)==DECK
    d=folder(h,i)
    reverse=lambda s:list(s)[::(-1 if rev else 1)]
    for a in reverse(ARMS):
        actor,rec=load(h,i,c,a)
        fixed=identity(actor)
        with sim.model.routed(actor.author.net,"slow"):
            for block in reverse(range(8)):
                t=time.monotonic()
                accumulated=0.
                for n in reverse(range(12*block,12*block+12)):
                    dest=path(d,c,a,n,rev)
                    assert dest==dest.resolve()
                    guard(h,i,t)
                    task=cases.deck(i)[n]
                    ref=sealed(path(d,c,a,n))["proof"]if rev else None
                    if not dest.exists():
                        now=time.monotonic()
                        value=session(actor,d,c,a,n,task,ref["value"]["snapshot"]if rev else None)
                        compare(h,i,c,a,value,task)
                        case=dict(i=i,code=code(),course=c,arm=a,n=n,value=value,actor=fixed,package=rec["sha"])
                        if rev:assert case==ref
                        save(dest,dict(proof=case,digest=pin(case),seconds=time.monotonic()-now))
                    x=sealed(dest)
                    y=x["proof"]
                    if rev:assert y==ref
                    assert y["package"]==rec["sha"]and y["actor"]==fixed and y["code"]==code()
                    assert y["value"]["facts"]==pin(task)and y["value"]["snapshot"]==sha(snapshot(d,c,a,n))
                    accumulated+=x["seconds"]
                print("PROSCENIUM",i,phase,a,block,round(accumulated,1),flush=True)
                guard(h,i,t)
                assert accumulated<3600
        assert identity(actor)==fixed
        del actor
        gc.collect()
        if rev and c=="returning":validated(h,i,c,a)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:start(Path(sys.argv[1]),int(v),sys.argv[3])
