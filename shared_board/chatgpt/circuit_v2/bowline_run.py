"""BOWLINE. Keep the same emitter, interrogate it with no assumed answer actions."""
from pathlib import Path
from functools import partial
from unittest.mock import patch
import time,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bobstay_run as earlier
import bowline_cell as cell
from bobstay_run import src,torch,sha,pin,fingerprint,read,save,sim,setup
from bowline_cell import MODES
ROOT="v2bowline29"


def folder(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(q.stat().st_size for q in (h/ROOT).rglob("*")if q.is_file())<2**31


def config(h,i):
    parent=earlier.config(h,i)
    return dict(seed=i,model=parent["model"],package=parent["package"],prior=pin(parent),
             body=sha(Path(cell.__file__)),run=sha(Path(__file__)),engine=str(torch.__version__))


def reference(h,i,kind,n,repeat):
    d=earlier.folder(h,i)
    r=earlier.record(d,kind,n)
    assert r["proof"]["cfg"]==earlier.config(h,i)
    if repeat:assert r["proof"]==earlier.record(d,kind,n,"repeat")["proof"]
    return r["proof"]["result"]["complete"]


def path(d,arm,kind,n,phase):return d/f"{arm}_{kind}_{n}_{phase}.json"


def checked(d,arm,kind,n,phase):
    p=path(d,arm,kind,n,phase)
    result=read(p)
    y=result["proof"]
    assert result["stamp"]==pin(y)and (y["arm"],y["kind"],y["n"])==(arm,kind,n)
    return result


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("exam","repeat","check")
    d=folder(h,i)
    config0=config(h,i)
    actor,doc=src.load(h,i,"joint")
    assert doc["sha"]==config0["package"]and src.identity(actor)==config0["model"]
    auth=actor.author
    gauge=earlier.wire.attach(actor)
    checking=phase=="check"
    again=phase=="repeat"
    def order(x):return list(x)[::(-1 if again else 1)]
    with sim.model.routed(auth.net,"slow"):
        for arm in order(MODES if checking else MODES[1:]):
            with patch.object(cell.prior,"offer",partial(cell.apply,arm)):
                for kind,records in order(src.deck(i).items()):
                    for offset in order((0,)if checking else(0,12)):
                        begin=time.monotonic()
                        spent=0.
                        for n in order([0]if checking else range(offset,offset+12)):
                            guard(h,begin)
                            x=records[n]
                            p=path(d,arm,kind,n,phase)
                            assert p==p.resolve()
                            if not p.exists():
                                t=time.monotonic()
                                gauge.reset("forward")
                                y=src.question(h,i,auth,kind,x,again)
                                record=dict(cfg=config0,arm=arm,kind=kind,n=n,y=y)
                                if arm=="original":assert y==reference(h,i,kind,n,False)
                                if again:assert record==checked(d,arm,kind,n,"exam")["proof"]
                                if phase=="exam"and n==0:assert record==checked(d,arm,kind,n,"check")["proof"]
                                save(p,dict(proof=record,stamp=pin(record),seconds=time.monotonic()-t))
                            z=checked(d,arm,kind,n,phase)
                            assert z["proof"]["cfg"]==config0 and z["proof"]["y"]["task"]==pin(x)
                            if again:assert z["proof"]==checked(d,arm,kind,n,"exam")["proof"]
                            spent+=z["seconds"]
                            guard(h,begin)
                            if checking or n%4==(0 if again else 3):
                                print("BOWLINE",i,phase,arm,kind,n,round(spent,1),flush=True)
                        assert spent<3600
    auth.net["treadle"]=gauge.edge.original
    assert cell.prior.offer is cell.prior_offer and src.identity(actor)==config0["model"]


def gradecase(cases,task,tag,y):
    from pilothouse_report import utterance,ask
    from bowline_counts import ASK
    assert y["task"]==pin(task)
    out=[]
    def log(key,k,msg,target="",test=None):
        row=utterance(msg)
        exact,loose=ask(target,msg)
        on=int(msg["ids"][0]==msg["internal"][0])
        gaps=test["gap"]if test else []
        out.append(dict(**tag,key=key,k=k,task=y["task"],point=y["point"],**row,
            internal=int(bool(gaps)and min(gaps)>1.e-6),five=int(bool(gaps)and min(gaps)>1.e-6 and len(gaps)<=5),
            exact=exact,loose=loose,width=len(gaps),lead_ok=on,first=pin(msg["ids"][0]),
            moves=pin((msg["ids"],msg["raw"])),strength=pin(msg["prob"])))
    for j,t in enumerate(y["context"]):log("context",j,t)
    for key in task["probes"]:
        for j,t in enumerate(y["forks"][key]):
            expected=""
            if key in ASK:expected=task["correct"][ASK.index(key)]
            elif j:expected=task["other"]if tag["kind"]=="route"else cases[tag["n"]]["foil"][2]
            log(key,j,t,expected,y["checks"].get(key))
    return out


def report(h):
    import bowline_counts as public
    from tacet_cases import play
    from report import output
    from loom_counts import rows
    models=[];times=[];lines=[]
    for i in (1,2,3):
        if not (h/ROOT/str(i)/"family_route_0_repeat.json").exists():continue
        cfg=config(h,i)
        prev=play("direct")
        d=folder(h,i)
        sample=[];clock=[]
        for arm in MODES:
            for kind,tasks in src.deck(i).items():
                for n,task in enumerate(tasks):
                    tag=dict(seed=i,arm=arm,kind=kind,n=n)
                    if arm=="original":
                        data=reference(h,i,kind,n,True)
                        if n==0:assert checked(d,arm,kind,n,"check")["proof"]["y"]==data
                    else:
                        x,y=[checked(d,arm,kind,n,k)for k in ("exam","repeat")]
                        assert x["proof"]==y["proof"]and x["proof"]["cfg"]==cfg
                        data=x["proof"]["y"]
                        clock.append(dict(**tag,exam=x["stamp"],repeat=sha(path(d,arm,kind,n,"repeat")),
                                             ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
                    sample.extend(gradecase(prev,task,tag,data))
        models.append(dict(**cfg,receipts=pin(sample),times=pin(clock)))
        lines.extend(sample)
        times.extend(clock)
    table=dict(models=models,times=times,lines=lines,**public.public(models,times,lines))
    for k,v in table.items():
        for j in range(0,len(v),768):output(f"bowline_{k}_{j//768+1:03d}.csv",v[j:j+768])
        assert list(rows(k,"bowline"))==v
    public.verify()


if __name__=="__main__":
    setup()
    if sys.argv[3]=="grade":report(Path(sys.argv[1]))
    else:
        for i in sys.argv[4:]:run(Path(sys.argv[1]),int(i),sys.argv[3])
