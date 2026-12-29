"""CROSSWALK. Take a single decision from the active reader. Feed it into the same writer."""
from contextlib import nullcontext
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import promptline_run as line
import intermission_run as voice
import crosswalk_cases as cases
from intermission_run import lab,sim,earlier,identity,grouped,cell,read,save,torch,sha,setup,pin,rows
from crosswalk_cases import ARMS,COUPLED,READERS,BRIDGE,deck

STAMP="f975e81086df7864dbe514098446a1ec0770342bbb3196fa54cf440ddd957dfe"
ROOT="v2crosswalk29"


def folder(h,i):
    assert i in (1,2,3) and h.is_dir() and h==h.resolve()
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(d,start,elapsed=0):
    assert max(time.monotonic()-start,elapsed)<3600
    assert shutil.disk_usage(d).free>17*2**30
    assert sum(q.stat().st_size for q in d.iterdir()if q.is_file())<512*2**20


def code():
    return dict(program=sha(Path(__file__)),design=sha(Path(cases.__file__)),
                author=pin(voice.code()),sensor=pin(line.code()))


def reference(h,i):
    assert cases.audit(i)==STAMP
    d=line.folder(h,i)
    first=lab.sealed(d/"visits.json")
    assert first==lab.sealed(d/"again.json")
    cfg=lab.sealed(d/"check.json")["proof"]["cfg"]
    assert cfg==first["proof"]["cfg"] and cfg["seed"]==i and cfg["code"]==grouped(line.code)
    assert cfg["count"]==7047 and cfg["fixed"]==61440
    assert cfg["engine"]==str(torch.__version__)
    assert first["proof"]["ids"]==list(BRIDGE)
    saved=[r for r in rows("visits","promptline")if r["seed"]==i and r["arm"]=="together"]
    assert [r["n"]for r in saved]==list(BRIDGE)
    prior=voice.reference(h,i)
    ref={}
    for j,source in enumerate(saved):
        n=BRIDGE[j]
        ref["joint",j]=prior["normal",n]
        a,b=[lab.sealed(line.path(d,"together",n,v)) for v in ("visits","again")]
        assert a["proof"]==b["proof"] and first["proof"]["items"]["together"][j]==a["digest"]
        assert a["proof"]["cfg"]==pin(cfg)
        r=a["proof"]["data"]
        assert r["facts"]==pin(deck(i)[j])and pin(r)==source["digest"]
        assert r["snapshot"]==sha(d/f"together_{n}.pt")
        ref["reader",j]=(pin(r["history"]),pin(r["checks"]))
    result=dict(seed=i,package=cfg["package"],actor=cfg["writer"],head=cfg["together"],
                projection=cfg["basis"],engine=cfg["engine"],deck=STAMP,scripts=grouped(code),
                count=lab.TOTAL,bridge=pin(sorted(ref.items())),source=pin(cfg))
    return result,ref


def placed(author,head,p,text,state):
    if head is None:return nullcontext()
    return line.live.listening(author,head,p,text,state is None)


def pulse(actor,head,p,mode,text,state):
    # The hook belongs on the replacement itself. Installing it before
    # replacing the reader silently misses the decision.
    with placed(actor.author,head,p,text,state) as listen,cell.linked(actor,mode) as link:
        link.samples=[]
        value,nxt,scores=earlier.runline(actor.author,text,state)
        assert link.steps==1 and link.offer.item()==value["route"]
        samples=link.samples
        assert len(samples)==len(value["ids"]) and samples[0][0]==0
        if mode=="normal" or link.offer.item()==0:
            assert all(s==0 and a==b for s,a,b in samples)
        changed=[j for j,(_,a,b)in enumerate(samples)if a!=b]
        firing=dict(gain=round(link.offer.item()*1.e6),hits=sum(q[0]>0 for q in samples),
                    maximum=round(max(q[0]for q in samples)*1.e6),changes=len(changed),
                    first=changed[0]+1 if changed else 0,stamp=pin(samples))
        mark=listen.mark if listen is not None else None
        assert (mark is None)==(head is None)
    return value,nxt,scores,firing,mark


def visit(actor,head,p,d,a,n,x,twin):
    state=None
    hist,obs,charges,checks=[],[],[],[]
    mode="coupled" if a in COUPLED else "normal"
    active=head if a in READERS else None
    for k,(role,text) in enumerate(x["turns"]):
        if k==len(x["turns"])-1:
            assert state is not None and role=="place"
            snapshot,restored=lab.restore(lab.snapshot(d,"visit",a,n),state,twin)
            if twin is not None:state=restored
        z,state,scores,firing,mark=pulse(actor,active,p,mode,text,state)
        hist.append(z)
        obs.append(mark)
        charges.append(firing)
        if role=="route":checks.append(earlier.examiner(actor.author,scores,x["endpoint"]))
    assert len(checks)==1 and hist[0]["before"]is None
    assert all(u["reply"]["state"]==v["before"]for u,v in zip(hist,hist[1:]))
    return dict(history=hist,pulse=charges,observed=obs,checks=checks,snapshot=snapshot,study=pin(x))


def target(d,a,n,phase):
    assert a in ARMS and n in range(60)and phase in ("check","exam","repeat")
    z=d/f"{a}_{n}_{phase}.json"
    assert z.resolve()==z
    return z


def sealed(d,cfg,ref,a,n,phase):
    r=lab.sealed(target(d,a,n,phase))
    z=r["proof"]
    assert (z["arm"],z["n"],z["config"])==(a,n,pin(cfg))
    value=z["data"]
    case=deck(cfg["seed"])[n]
    assert value["study"]==pin(case) and value["snapshot"]==sha(lab.snapshot(d,"visit",a,n))
    assert len(value["history"])==len(value["pulse"])==len(value["observed"])==len(case["turns"])
    assert all(q["query"]==pin(s) for q,(k,s)in zip(value["history"],case["turns"],strict=True))
    if (a,n)in ref:assert (pin(value["history"]),pin(value["checks"]))==ref[a,n]
    return r


def prepared(h,i,cfg):
    actor,rec=grouped(lambda:lab.load(h,i,"returning","joint"))
    head,r=grouped(lambda:line.training.reader(h,i,"together"))
    p=line.v.basis()
    assert identity(actor)==cfg["actor"] and rec["sha"]==cfg["package"]
    assert pin(r)==cfg["head"]["source"] and line.fingerprint(p)==cfg["projection"]
    assert line.fingerprint(head.state_dict())==cfg["head"]["values"]
    assert not head.training and all(not q.requires_grad for q in head.parameters())
    assert sum(v.numel()for v in actor.author.command.parameters())==sum(v.numel()for v in head.parameters())==7047
    return actor,head,p


def compare(first,second):
    # Both siblings must agree through the first contact changed by the return.
    for j,(a,b)in enumerate(zip(first["history"],second["history"],strict=True)):
        assert a["before"]==b["before"]
        assert first["observed"][j]==second["observed"][j]
        assert a["prob"]==b["prob"] and a["route"]==b["route"]
        assert a["ids"][0]==b["ids"][0] and a["raw"][0]==b["raw"][0]
        if second["pulse"][j]["hits"]:return
        assert a==b


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    start=time.monotonic()
    d=folder(h,i)
    cfg,ref=reference(h,i)
    actor,head,p=prepared(h,i,cfg)
    guard(d,start)
    check=phase=="check"
    rev=phase=="repeat"
    step=-1 if rev else 1
    if not check:
        for a in ARMS:sealed(d,cfg,ref,a,0,"check")
    with sim.model.routed(actor.author.net,"slow"):
        for a in ARMS[::step]:
            for off in ([0]if check else list(range(0,60,6))[::step]):
                t=time.monotonic()
                elapsed=0.
                for n in ([0]if check else list(range(off,off+6))[::step]):
                    guard(d,t,elapsed)
                    prior=sealed(d,cfg,ref,a,n,"exam")["proof"]if rev else None
                    out=target(d,a,n,phase)
                    if not out.exists():
                        begin=time.monotonic()
                        snapshot=prior["data"]["snapshot"]if rev else None
                        data=visit(actor,head,p,d,a,n,deck(i)[n],snapshot)
                        proof=dict(arm=a,n=n,config=pin(cfg),data=data)
                        if rev:assert proof==prior
                        save(out,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-begin))
                    item=sealed(d,cfg,ref,a,n,phase)
                    if rev:assert item["proof"]==prior
                    if n==0 and not check:assert item["proof"]==sealed(d,cfg,ref,a,0,"check")["proof"]
                    if a in COUPLED and not rev:
                        plain="reader" if a=="both"else "joint"
                        compare(sealed(d,cfg,ref,plain,n,phase)["proof"]["data"],item["proof"]["data"])
                    elapsed+=item["seconds"]
                    guard(d,t,elapsed)
                print("CROSSWALK",i,phase,a,off,round(elapsed,1),flush=True)
            assert identity(actor)==cfg["actor"] and line.fingerprint(head.state_dict())==cfg["head"]["values"]
    assert grouped(code)==cfg["scripts"] and line.fingerprint(p)==cfg["projection"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
