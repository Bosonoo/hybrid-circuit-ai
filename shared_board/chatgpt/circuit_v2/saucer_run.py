"""SAUCER. Matched free dialogue before and after the additional story course."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teacup_run as study
from teacup_run import prior,sim,hear,pin,identity,setup,save,sha,cases,fingerprint,torch

ROOT="v2saucer30"
ARMS=("early","raw_early","raw_later")


def place(h,i):
    d=h/ROOT/str(i)
    assert h.resolve()==h and h.is_dir() and i in (1,2,3)
    assert d.resolve()==d and all(not(p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def path(d,a,j,s):
    assert a in ARMS and j in range(16)and s in ("exam","repeat","state")
    p=d/(f"{a}_{j}_{s}"+(".pt"if s=="state"else".json"))
    assert p.resolve()==p
    return p


def record(d,a,j,s,cfg):
    z=hear.lab.sealed(path(d,a,j,s))
    q=z["proof"]
    assert (q["j"],q["arm"],q["cfg"])==(j,a,pin(cfg))
    assert len(q["log"])==6 and sha(path(d,a,j,"state"))==q["saved"]
    return z


def verified(h,i,which):
    assert which in ("opening","returning")
    verify=hear.lab.sealed(prior.folder(h,i)/"check.json")["proof"]
    assert verify["script"]==sha(Path(prior.__file__)) and verify["deck"]==cases.audit()==prior.STAMP
    model,receipt=hear.grouped(lambda:hear.lab.load(h,i,which,"joint"))
    later=hear.grouped(lambda:hear.lab.proof(h,i))
    expected=later["cfg"]["parent"]if which=="opening"else later["sha"]
    assert receipt["sha"]==expected and fingerprint(model.author.command.state_dict())==verify["direct"]
    assert later["sha"]==verify["pack"]and expected==receipt["sha"]
    cfg=dict(seed=i,pack=expected,model=identity(model),engine=str(torch.__version__),direct=verify["direct"],
             course=which,deck=cases.audit(),reference=pin(verify),steps=640 if which=="opening"else 2560,
             source=sha(Path(__file__)),layer=sha(Path(study.__file__)),pair=pin(ARMS))
    n=prior.CAL
    if which=="opening":
        base=hear.lab.path(hear.lab.folder(h,i),"opening","joint",n,False)
        original=hear.lab.sealed(base)
        q,=[x for x in hear.rows("records","proscenium")if x["seed"]==i and x["arm"]=="joint"
            and x["course"]=="opening"and x["n"]==n]
        assert q["digest"]==original["digest"]
        samples=original["proof"]["value"]["history"]
    else:
        assert cfg["model"]==verify["author"]
        original=hear.lab.sealed(hear.path(hear.folder(h,i),"coupled",n,"exam"))
        assert original["digest"]==verify["before"]
        samples=original["proof"]["data"]["history"]
    cfg["calibration"]=original["digest"]
    text=[msg for _,msg in hear.deck(i)[n]["turns"]]
    with sim.model.routed(model.author.net,"slow"),hear.cell.linked(model,"normal"if which=="opening"else"coupled"):
        assert prior.history(model.author,text)["log"]==samples
    assert identity(model)==cfg["model"]
    return model,cfg


def run_arm(actor,cfg,d,a,rev):
    total=0.
    t=time.monotonic()
    s="repeat"if rev else "exam"
    step=-1 if rev else 1
    code=d/(cfg["course"]+".json")
    assert code.resolve()==code
    if not code.exists():save(code,cfg)
    assert hear.read(code)==cfg
    with sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"),study.cut(
                 actor.author,"mouth"if a.startswith("raw_")else"direct"):
        for j in range(16)[::step]:
            prior.guard(d,t,total)
            p=path(d,a,j,s)
            old=record(d,a,j,"exam",cfg)["proof"]if rev else None
            if not p.exists():
                start=time.monotonic()
                data=prior.history(actor.author,cases.deck()[j],path(d,a,j,"state"),old["saved"]if rev else None)
                item=dict(cfg=pin(cfg),arm=a,j=j,**data)
                if rev:assert item==old
                save(p,dict(proof=item,digest=pin(item),seconds=time.monotonic()-start))
            z=record(d,a,j,s,cfg)
            if rev:assert z["proof"]==old
            if a.startswith("raw_"):assert all(l["base"]==l["raw"] for l in z["proof"]["log"])
            if (j%2==1)==(step==1):
                assert record(d,a,j-step,s,cfg)["proof"]["log"][:3]==z["proof"]["log"][:3]
            total+=z["seconds"]
            prior.guard(d,t,total)
            if (j+rev)%4==3 or j==0:print("SAUCER",cfg["seed"],a,s,j,round(total,1),flush=True)
    assert identity(actor)==cfg["model"]


@torch.no_grad()
def main(h,i,s):
    assert s in ("exam","repeat")and not sys.flags.optimize
    d=place(h,i)
    rev=s=="repeat"
    prior.guard(d,time.monotonic())
    first,last=("opening","returning")if rev else("returning","opening")
    probe,base=verified(h,i,first)
    del probe
    gc.collect()
    actor,cfg=verified(h,i,last)
    assert base["pack"]!=cfg["pack"]and base["direct"]==cfg["direct"]
    print("SAUCER calibrated",i,s,base["pack"][:10],cfg["pack"][:10],flush=True)
    for name in (last,first):
        if name==first:
            actor,rec=hear.grouped(lambda:hear.lab.load(h,i,name,"joint"))
            cfg=base
            assert base["model"]==identity(actor)and base["pack"]==rec["sha"]
        for a in (ARMS[::-1]if rev else ARMS):
            if (a=="raw_later")== (name=="returning"):run_arm(actor,cfg,d,a,rev)
        del actor
        gc.collect()


if __name__=="__main__":
    setup()
    main(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
