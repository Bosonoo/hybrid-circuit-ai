"""One frozen Joint author. A tape recorder is disjoint from the action and state."""
from pathlib import Path
from unittest.mock import patch
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilothouse_run as src
import bobstay_cell as wire
from pilothouse_run import (sha,pin,setup,TOTAL,torch,sim,save,read,fingerprint,
                            cases,DECK,frozen,outgoing,examiner)
from bobstay_cell import ARMS
ROOT="v2bobstay29"
ASK=cases.TASKS[:4]


def folder(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(h,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(x.stat().st_size for x in (h/ROOT).rglob("*")if x.is_file())<2**31


def config(h,i):
    parent=src.proof(h,i)
    locked=read(src.folder(h,i)/"speech.json")
    assert locked["package"]==parent["sha"]and locked["code"]==src.code()
    return dict(seed=i,n=TOTAL,deck=DECK,package=parent["sha"],start=pin(locked),
                model=locked["models"]["joint"],parent=pin(src.code()),role=sha(Path(wire.edge.__file__)),
                cell=sha(Path(wire.__file__)),run=sha(Path(__file__)),engine=str(torch.__version__))


def prior(h,i,kind,n):
    q=src.sealed(src.folder(h,i),"joint",kind,n)
    x=q["proof"]
    assert x["kind"]==kind and x["n"]==n and x["arm"]=="joint"
    assert x["meta"]==pin(read(src.folder(h,i)/"speech.json"))
    return x["data"]


def data(d,kind,n,phase):
    return d/f"{kind}_{n}_{phase}.json"


def record(d,kind,n,phase="exam"):
    z=read(data(d,kind,n,phase))
    q=z["proof"]
    assert pin(q)==z["stamp"]and q["kind"]==kind and q["n"]==n
    return z


def observe(t,tap,mode,x,old,k):
    tap.reset(mode)
    baseline=t.signals
    pulses=[]
    def spy(*args):
        step=baseline(*args)
        pulses.append(step[4].clone())
        return step
    locked=fingerprint(old)
    with patch.object(t,"signals",spy):
        result,_,scores=outgoing(t,x["probes"][k],frozen(old),True)
    assert len(pulses)==1 and fingerprint(old)==locked
    item,=result
    assert item["before"]==locked and len(tap.history)==len(item["ids"])
    tape=[]
    for j,(features,previous,current)in enumerate(tap.history):
        c=torch.tensor(current,dtype=pulses[0].dtype)
        if not j:
            assert not any(previous)and not features[-1]
            c=c+pulses[0][0]
        assert int(c.argmax())==item["routes"][j]
        tape.append(dict(logits=c.tolist(),carry=previous,echo=features[17:32],end=features[32:47]))
    check=examiner(t,scores,x["correct"][ASK.index(k)])
    return dict(voice=item,path=tape,test=check)


def trial(t,tap,kind,x,rev,ref):
    assert ref["task"]==pin(x)
    def order(seq):return reversed(list(seq))if rev else seq
    # The complete Forward case gets its own opening. The comparative probes
    # always start from a reproduction of the original, even if the openings differ.
    tap.reset("forward")
    begin,history=outgoing(t,x["context"],None)
    stamp=fingerprint(history)
    probes={}
    for k in order(x["probes"]):
        tap.reset("forward")
        if k in ASK:
            y=observe(t,tap,"forward",x,history,k)
            probes[k]=y
        else:
            y,_=outgoing(t,x["probes"][k],frozen(history))
            probes[k]=y
        assert fingerprint(history)==stamp
    complete=dict(context=begin,point=stamp,task=pin(x),forks={},checks={})
    for k,y in probes.items():
        if k in ASK:
            complete["forks"][k]=[y["voice"]]
            complete["checks"][k]=y["test"]
        else:complete["forks"][k]=y
    matched={}
    if kind=="route":
        same=history
        if stamp!=ref["point"]or begin!=ref["context"]:
            tap.reset("normal")
            z,same=outgoing(t,x["context"],None)
            assert z==ref["context"]
        assert fingerprint(same)==ref["point"]
        for k in order(ASK):
            group={}
            for mode in order(ARMS):
                if mode=="forward"and fingerprint(same)==stamp:r=probes[k]
                else:r=observe(t,tap,mode,x,same,k)
                if mode=="normal":assert r["voice"]==ref["forks"][k][0]
                assert r["test"]==ref["checks"][k]
                group[mode]=r
            assert len({pin(y["path"][0])for y in group.values()})==1
            assert len({y["voice"]["ids"][0]for y in group.values()})==1
            matched[k]=group
    return dict(complete=complete,matched=matched,prior=pin(ref))


def verified(h,i):
    cfg=config(h,i)
    d=folder(h,i)
    timings=[];table={}
    for kind,tasks in src.deck(i).items():
        table[kind]=[]
        for n,x in enumerate(tasks):
            a,b=[record(d,kind,n,j)for j in ("exam","repeat")]
            doc=a["proof"]
            assert doc==b["proof"]and doc["cfg"]==cfg
            r=doc["result"]
            assert r["complete"]["task"]==pin(x)and r["prior"]==pin(prior(h,i,kind,n))
            assert len(r["matched"])==4*int(kind=="route")
            table[kind].append(r)
            timings.append(dict(seed=i,kind=kind,n=n,exam=a["stamp"],repeat=sha(data(d,kind,n,"repeat")),
                                exam_ms=round(1000*a["seconds"]),repeat_ms=round(1000*b["seconds"])))
    return table,timings


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    d=folder(h,i)
    cfg=config(h,i)
    actor,rec=src.load(h,i,"joint")
    assert cfg["model"]==src.identity(actor)and rec["sha"]==cfg["package"]
    check=phase=="check"
    rev=phase=="repeat"
    def order(seq):return reversed(list(seq))if rev else seq
    t=actor.author
    monitor=wire.attach(actor)
    with sim.model.routed(t.net,"slow"):
        for kind,tasks in order(src.deck(i).items()):
            if check and kind!="route":continue
            for group in order((0,12)):
                if check and group:continue
                t0=time.monotonic()
                tt=0.
                for n in order(range(group,group+12)):
                    if check and n:continue
                    guard(h,t0)
                    a=time.monotonic()
                    p=data(d,kind,n,phase)
                    assert p==p.resolve()
                    x=tasks[n]
                    ref=prior(h,i,kind,n)
                    if not p.exists():
                        y=trial(t,monitor,kind,x,rev,ref)
                        proof=dict(cfg=cfg,kind=kind,n=n,result=y)
                        if rev:assert proof==record(d,kind,n)["proof"]
                        if phase=="exam"and not n and kind=="route":assert proof==record(d,kind,n,"check")["proof"]
                        save(p,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-a))
                    got=record(d,kind,n,phase)
                    assert got["proof"]["cfg"]==cfg and got["proof"]["result"]["prior"]==pin(ref)
                    if rev:assert got["proof"]==record(d,kind,n)["proof"]
                    tt+=got["seconds"]
                    assert tt<3600
                    if n%4==(0 if rev else 3)or check:print("BOBSTAY",i,phase,kind,n,round(tt,1),flush=True)
                guard(h,t0)
    t.net["treadle"]=monitor.edge.original
    assert src.identity(actor)==cfg["model"]
    if rev:verified(h,i)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),int(v),sys.argv[3])
