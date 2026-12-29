"""Independent original PROSCENIUM Opening visits. Only the twelve registered controls."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midship_run as task
from midship_run import old,pin,sha,setup,save,torch,CONTROL,identity,grouped


def site(h,i):
    assert i in (2,3)
    root=task.folder(h,i)
    p=root/"original"
    assert p.resolve()==p
    p.mkdir(exist_ok=True)
    return p


def budget(d,t,s=0):
    task.guard(d.parent,t,s)
    assert sum(f.stat().st_size for f in d.iterdir()if f.is_file())<32*2**20
    assert sum(f.stat().st_size for f in d.parent.rglob("*")if f.is_file())<384*2**20


def lineage():
    return dict(study=sha(Path(__file__)),session=pin(old.code()),panels=sha(Path(old.cases.__file__)))


def record(d,i,n,rev,cfg):
    path=old.path(d,"opening","joint",n,rev)
    assert path.resolve()==path and n in CONTROL
    r=old.sealed(path)
    q=r["proof"]
    assert q["origin"]==cfg and q["i"]==i and q["n"]==n
    x=old.cases.deck(i)[n]
    assert x==task.deck(i)[CONTROL.index(n)]
    value=q["value"]
    assert value["facts"]==pin(x) and len(value["checks"])==1 and value["snapshot"]==sha(old.snapshot(d,"opening","joint",n))
    assert [z["query"]for z in value["history"]]==[pin(line)for k,line in x["turns"]]
    assert all(a["reply"]["state"]==b["before"]for a,b in zip(value["history"],value["history"][1:]))
    return r


@torch.no_grad()
def generate(h,i,phase):
    assert phase in ("base","reverse")
    rev=phase=="reverse"
    step=-1 if rev else 1
    d=site(h,i)
    budget(d,time.monotonic())
    assert old.cases.audit(i)==old.DECK and task.case.audit(i)==task.STAMP[i-1]
    actor,receipt=grouped(lambda:old.load(h,i,"opening","joint"))
    stamp=identity(actor)
    cfg=grouped(lineage)
    with old.sim.model.routed(actor.author.net,"slow"):
        for block in (CONTROL[:6],CONTROL[6:])[::step]:
            t=time.monotonic()
            spent=0.
            for n in block[::step]:
                budget(d,t,spent)
                dest=old.path(d,"opening","joint",n,rev)
                assert dest==dest.resolve()
                earlier=record(d,i,n,False,cfg)["proof"] if rev else None
                if not dest.exists():
                    now=time.monotonic()
                    x=old.cases.deck(i)[n]
                    before=earlier["value"]["snapshot"]if rev else None
                    value=old.session(actor,d,"opening","joint",n,x,before)
                    proof=dict(i=i,n=n,value=value,actor=stamp,package=receipt["sha"],origin=cfg)
                    if rev:assert proof==earlier
                    save(dest,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-now))
                current=record(d,i,n,rev,cfg)
                if rev:assert current["proof"]==earlier
                assert current["proof"]["actor"]==stamp and current["proof"]["package"]==receipt["sha"]
                spent+=current["seconds"]
                budget(d,t,spent)
            print("MIDSHIP control",i,phase,block[0],round(spent,1),flush=True)
    assert stamp==identity(actor)


def controls(h,i):
    d=site(h,i)
    cfg=grouped(lineage)
    results={}
    for n in CONTROL:
        a,b=[record(d,i,n,rev,cfg) for rev in (False,True)]
        assert a["proof"]==b["proof"]
        results[n]=(a,b)
    return results


def independent(h,i):
    archive=controls(h,i)
    meta=task.cpu.stamp(h,i)[1]
    result={}
    for j,n in enumerate(CONTROL):
        u=archive[n][0]["proof"]
        assert u["actor"]==meta["actor"] and u["package"]==meta["package"]
        r=u["value"]
        result[j]=pin((r["history"],r["checks"]))
    return result


@contextmanager
def use(i):
    if i==1:
        yield
        return
    assert i in (2,3)
    import midship_mask as mask
    digest=task.digest
    def sources():return dict(digest(),opening=pin(lineage()))
    # All new cards get masked. Do not import labels from a missing archive.
    def ungraded(seed):
        assert seed==i
        return {}
    with patch.multiple(task,reference=independent,digest=sources),patch.object(mask,"known",ungraded):
        yield


def main(h,i,phase):
    assert i in (2,3)
    if phase in ("base","reverse"):return generate(h,i,phase)
    with use(i):
        if phase=="mask":
            import midship_mask
            return midship_mask.gather(h,i,True)
        return task.run(h,i,phase)


if __name__=="__main__":
    setup()
    main(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
