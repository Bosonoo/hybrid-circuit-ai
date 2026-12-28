"""TALKBACK delivery. Assemble a single checkpoint and measure complete simulated visits."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import talkback_run as task
from talkback_run import sim,torch,read,sha,pin,save,rows,join,fingerprint,setup
from fairlead_cell import Decide,PARAMS
from bandstand_cases import cases
from reed_run import roll,direct,controls
from streetcar_cell import verified,unpack

PANELS=("pagedirect0","pagedirect1","pagecancel0","pagecancel1")
ROOT="v2delivery28"
SIZE=sim.model.COUNT+PARAMS
assert SIZE==52773506


def folder(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def costs(h,t):
    task.guard(h,t)
    assert sum(x.stat().st_size for x in (h/ROOT).rglob("*")if x.is_file())<2**31


def code():return dict(core=pin(task.code()),delivery=sha(Path(__file__)))


def header(h,i):
    d=task.place(h,i)
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    proof=x["proof"];cfg=proof["cfg"]
    row,=[r for r in rows("runs","talkback")if r["seed"]==i]
    assert proof==y["proof"]and x["stamp"]==y["stamp"]==pin(proof)==row["exam"]
    assert sha(d/"repeat.json")==row["repeat"]and row["pack"]==cfg["pack"]
    assert cfg["seed"]==i and cfg["code"]==task.code()and cfg["deck"]==pin(task.trials(i))
    assert cfg["engine"]==str(torch.__version__)
    return dict(seed=i,code=code(),old=cfg["pack"],writer=cfg["model"],decision=cfg["course"]["direct"],
                first=x["stamp"],n=SIZE,engine=cfg["engine"],lesson=cfg["earlier"],deck=cfg["deck"])


def fingerprint_actor(actor):
    return fingerprint(actor.author.net.state_dict()),fingerprint(actor.author.observer.state_dict())


def load(path,seal):
    pkg=verified(path,seal["sha"],256*2**20)
    assert set(pkg)=={"header","decision","screen"}
    hdr=pkg["header"]
    assert hdr==seal["header"]and hdr["code"]==code()and hdr["n"]==SIZE
    actor=unpack(pkg["screen"])
    reader=Decide()
    reader.load_state_dict(pkg["decision"],strict=True)
    reader.requires_grad_(False).eval()
    out=join(actor,{"direct":reader},"direct")
    assert fingerprint_actor(out)==(hdr["writer"],hdr["decision"])
    return out


@torch.no_grad()
def assemble(h,out,i):
    before=time.monotonic()
    d=folder(h,i);costs(h,before)
    rec=header(h,i)
    source=sim.folder(h,i)
    b=verified(source/"desk.pt",rec["old"],256*2**20)
    learner,record=task.train.load(h,i,"direct")
    assert fingerprint(learner.state_dict())==rec["decision"]
    assert b["identity"]["model"]==rec["writer"]
    path=d/"desk.pt";meta=d/"sealed.json"
    assert path==path.resolve()and meta==meta.resolve()
    if not path.exists():
        assert not meta.exists()and shutil.disk_usage(h).free>(17*2**30+256*2**20)
        pkg=dict(header=rec,decision=learner.state_dict(),screen=b)
        with path.open("xb")as f:torch.save(pkg,f)
    stamp=dict(sha=sha(path),header=rec,bytes=path.stat().st_size)
    agent=load(path,stamp)
    if not meta.exists():save(meta,stamp)
    assert read(meta)==stamp
    costs(h,before)
    print("TALKBACK combined",i,rec["n"],stamp["bytes"],stamp["sha"],flush=True)


def world(h,i):
    d=folder(h,i)
    sealed=read(d/"sealed.json")
    assert sealed["header"]==header(h,i)
    p=load(d/"desk.pt",sealed)
    atlas,ref=sim.atlas(h)
    assert ref==read(sim.folder(h,i)/"check.json")["ref"]
    return d,p,atlas,dict(seed=i,package=sealed["sha"],reference=ref,**{"source":pin(sealed["header"])})


def compatibility(actor,pixels,i):
    verified=[]
    for p in PANELS:
        q=cases(i,p)[0]
        verified.append(controls(actor,pixels,q))
    return pin(verified)


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    d,actor,pixels,info=world(h,i)
    repeat=phase=="repeat"
    def order(x):return list(x)[::(-1 if repeat else 1)]
    with sim.model.routed(actor.author.net,"slow"):
        info["leakage"]=compatibility(actor,pixels,i)
        checks=d/"check.json"
        if phase=="check"and not checks.exists():save(checks,info)
        assert read(checks)==info
        if phase=="check":return
        before=fingerprint_actor(actor)
        for p in order(PANELS):
            start=time.monotonic()
            spent=0.
            tasks=cases(i,p)
            # Save the first typed pick of the block if there is one, including
            # an unwanted key in a withdrawn request. Replay this exact case.
            for j in order(range(12)):
                costs(h,start)
                t0=time.monotonic()
                loc=d/f"{p}_{phase}{j}.json"
                assert loc.resolve()==loc
                task0=tasks[j]
                if loc.is_file():
                    old=read(loc)
                    value=old["proof"]
                    assert old["digest"]==pin(value)and value["identity"]==info and value["index"]==j
                    assert value["panel"]==p and value["task"]==pin(task0)
                    if repeat:assert value==read(d/f"{p}_exam{j}.json")["proof"]
                    spent+=old["seconds"]
                    continue
                checkpoint=d/f"{p}_restart.npz"
                if repeat:
                    earlier=read(d/f"{p}_exam{j}.json")["proof"]
                    use=any(z["snapshot"]for z in earlier["turns"])
                else:use=not checkpoint.exists()
                story=roll(actor,pixels,task0,checkpoint if use else None,repeat)
                locked=pin(story)
                # No scored event can refer to the direct, later comparison.
                lang=direct(actor,task0)
                assert locked==pin(story)
                proof=dict(identity=info,index=j,panel=p,task=pin(task0),turns=story,control=lang)
                if repeat:assert proof==earlier
                elapsed=time.monotonic()-t0
                save(loc,dict(digest=pin(proof),proof=proof,seconds=elapsed))
                spent+=elapsed
                print("TALKBACK delivery",i,phase,p,j,sum(x["press"]for x in story),
                       sum(x["submit"]for x in story),round(elapsed,2),round(spent,1),flush=True)
            assert spent<=3600 and fingerprint_actor(actor)==before
            costs(h,start)


if __name__=="__main__":
    setup()
    for k in sys.argv[4:]:
        if sys.argv[3]=="pre":assemble(Path(sys.argv[1]),Path(sys.argv[2]),int(k))
        else:run(Path(sys.argv[1]),int(k),sys.argv[3])
