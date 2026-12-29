"""Freeze the actual pre-question circuit. Retain, isolate and compare read-only copies."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seamark_probe as probe
import seamark_cases as cases
import missort_run as parent
from missort_run import (before,lab,torch,sim,deck,fingerprint,grouped,identity,save,pin,read,sha,setup)

ROOT="v2seamark29"
PROOF="4d48700bcf36ad467cc6a5b3484916ab573b5e05b8712e9603a3023cb4252109"
TEST=(0,17,24,25)


def folder(h,i):
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not(p/".git").exists()for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,spent=0):
    assert shutil.disk_usage(d).free>17*2**30 and max(time.monotonic()-t,spent)<3600
    assert sum(p.stat().st_size for p in d.iterdir() if p.is_file())<96*2**20


def cfg(h,i):
    old=parent.config(h,i)
    assert cases.identity(i)==PROOF
    home=parent.folders(h,i)
    assert read(home/"ready.json")==parent.ready(h,home,old)
    return dict(seed=i,package=old["reference"]["package"],study=PROOF,parent=pin(old),
                sources=pin([sha(Path(p))for p in (__file__,probe.__file__,cases.__file__)]),engine=str(torch.__version__))


def source(h,i,k,ref):
    d=parent.folders(h,i)
    pair=[lab.sealed(parent.path(d,k,p))for p in ("exam","repeat")]
    one=pair[0]
    assert one["proof"]==pair[1]["proof"]
    q=one["proof"]
    assert q["config"]==ref["parent"]and q["n"]==k
    assert q["record"]["task"]==pin(deck(i)[k])
    return q["record"]["conditions"]["coupled"],one["digest"]


def request(author,unit,text,state,expected,k):
    unit.offer=None
    result,nxt,scores,charges=parent.step(author,unit,text,state,"coupled")
    assert result==expected["history"][k]and charges==expected["reads"][k]
    action,_,sites,tape=author.sample[:4]
    keys=author.surface.lines([text])[1][:,:,:64]/8.
    assert sites.shape==keys.shape[:2]and len(expected["checks"])==1
    return sites.clone(),keys.clone(),action.clone(),tape.clone(),scores.clone(),expected["checks"][0],result


def measure(actor,unit,h,i,j,ref):
    case=cases.key(i)[j]
    early,ea=source(h,i,case["early"],ref)
    late,la=source(h,i,case["late"],ref)
    lines=deck(i)[case["late"]]["turns"]
    assert early["history"][:-4]==late["history"][:-4]
    state=None
    banks={}
    saved={}
    speaking=actor.author
    inputs={}
    for k,(role,text)in enumerate(lines[:-2]):
        assert role in cases.STAGES
        unit.offer=None
        answer,state,_,charges=parent.step(speaking,unit,text,state,"coupled")
        assert answer==late["history"][k]and charges==late["reads"][k]
        banks[role]=state[1].detach().clone()
        saved[role]=fingerprint(state)
        if role in cases.SOURCES:
            earlier=role=="account"
            expected=early if earlier else late
            offset=-4 if earlier else -2
            inputs[role]=request(speaking,unit,lines[-2][1],state,expected,offset)
            assert fingerprint(state)==saved[role]
    assert pin(lines[-2][1])==case["statement"]
    before_probe=fingerprint(banks)
    output=probe.explore(speaking,case,banks,inputs)
    assert before_probe==fingerprint(banks)
    notes=[]
    for s,model in zip(cases.SOURCES,(early,late),strict=True):
        turn=inputs[s][-1]
        judged=turn["reply"]
        text=judged["text"].strip().lower()
        wanted=case["words"][case["length"]]
        other=case["words"][-1 if case["length"]==1 else 1]
        assert turn["before"]==saved[s]and wanted!=other
        notes.append(dict(source=s,actual=int(judged["ended"]and text==wanted),
            other=int(judged["ended"]and text==other),spoken=int(turn["ids"][0]!=3),
            proposed=int(turn["raw"][0]!=3),state=saved[s],turn=pin(turn),
            before=turn["before"],after=judged["state"],internal=probe.hit(model["checks"][0])))
    return dict(j=j,ref=pin(ref),design=pin(case),early=ea,late=la,banks=before_probe,notes=notes,**output)


def path(d,j,mode):
    assert 0<=j<cases.N and mode in ("check","exam","repeat")
    p=d/f"{mode}_{j}.json"
    assert p.resolve()==p
    return p


def verified(d,j,mode,ref):
    data=lab.sealed(path(d,j,mode))
    z=data["proof"]
    assert z["ref"]==pin(ref)and z["j"]==j and z["design"]==pin(cases.key(ref["seed"])[j])
    assert len(z["choices"])==32 and len(z["direct"])==4 and len(z["notes"])==2
    if mode=="repeat":assert z==verified(d,j,"exam",ref)["proof"]
    if mode=="exam" and j in TEST:assert z==verified(d,j,"check",ref)["proof"]
    return data


@torch.no_grad()
def run(h,i,mode):
    d=folder(h,i)
    guard(d,time.monotonic())
    ref=cfg(h,i)
    if mode!="check":
        for j in TEST:verified(d,j,"check",ref)
    actor,receipt=grouped(lambda:lab.load(h,i,"returning","joint"))
    assert receipt["sha"]==ref["package"]
    baseline=identity(actor)
    schedule=list(TEST)if mode=="check"else list(range(cases.N))[::-1 if mode=="repeat"else 1]
    with before.cell.linked(actor,"coupled")as unit,sim.model.routed(actor.author.net,"slow"):
        for b in range(0,len(schedule),6):
            start=time.monotonic()
            spent=0.
            for j in schedule[b:b+6]:
                guard(d,start,spent)
                out=path(d,j,mode)
                if not out.exists():
                    t=time.monotonic()
                    z=measure(actor,unit,h,i,j,ref)
                    if mode=="repeat":assert z==verified(d,j,"exam",ref)["proof"]
                    if mode=="exam"and j in TEST:assert z==verified(d,j,"check",ref)["proof"]
                    save(out,dict(proof=z,digest=pin(z),seconds=time.monotonic()-t))
                spent+=verified(d,j,mode,ref)["seconds"]
            guard(d,start,spent)
            print("SEAMARK",i,mode,schedule[b],round(spent,2),flush=True)
    assert baseline==identity(actor)and parent.cell.parent.offer is parent.cell.ORIGINAL


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
