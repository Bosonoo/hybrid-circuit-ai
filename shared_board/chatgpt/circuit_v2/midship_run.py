"""MIDSHIP. Keep the fitted layer active during both listening and the writer's own words."""
from pathlib import Path
import sys,time,shutil,importlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midship_cases as case
import midpoint_cpu as cpu
import promptline_cell as live
import proscenium_run as old
import scene_inventory as inventory
from midpoint_run import restore,STEPS
from midship_cases import ARMS,CONTROL,deck,pin
from midpoint_material import source,torch,save,read,sha,identity,setup,obtain,fingerprint
from loom_counts import rows

ROOT = "v2midship29"
STAMP = (
"288db092722e5668bd6e81656777be2601d51b24f13b414674667ee8ca4608de",
"514f2b1ca8b3a459b081d43c5e66ade30a4f9bdbb5ba3e7d07ca404095ed39df",
"90038d6364cc08c2104c1ade7130f78fc8b4e08948159fbc84c090c25bb9dca1")
BLOCKS = (tuple(range(6)),tuple(range(6,12)),tuple(range(12,24)),tuple(range(24,36)))


def folder(h,i):
    assert i in (1,2,3) and h.is_dir() and h.resolve()==h
    d = h/ROOT/str(i)
    assert d.resolve()==d and all(not (p/".git").exists() for p in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(d,t,spent=0.):
    assert max(time.monotonic()-t,spent)<3600
    assert shutil.disk_usage(d).free>17*2**30
    assert sum(f.stat().st_size for f in d.iterdir() if f.is_file())<384*2**20


def digest():
    return dict(desk=sha(Path(__file__)), course=sha(Path(case.__file__)), command=sha(Path(live.__file__)),
                adapter=sha(Path(live.sensor.__file__)), placement=sha(Path(cpu.__file__)), old=pin(old.code()))


def grouped(fn):
    return inventory.grouped(fn,[importlib.import_module(n) for n in inventory.NODES])


def reference(h,i):
    p = old.folder(h,i)
    public = {v["n"]:v["digest"] for v in rows("records","proscenium") if
              v["seed"]==i and v["arm"]=="joint" and v["course"]=="opening"}
    result = {}
    for j,n in enumerate(CONTROL):
        a,b = [old.sealed(old.path(p,"opening","joint",n,rev)) for rev in (False,True)]
        assert a["proof"]==b["proof"] and a["digest"]==public[n]
        z = a["proof"]["value"]
        assert z["facts"]==pin(deck(i)[j])
        result[j] = pin((z["history"],z["checks"]))
    return result


def config(h,i):
    assert case.audit(i)==STAMP[i-1]
    _,info,control,q,_ = cpu.stamp(h,i)
    ref = reference(h,i)
    rec, = [z for z in rows("runs","midpoint") if z["seed"]==i]
    assert info["package"]==rec["package"] and q["stamp"]==rec["exam"]
    return dict(seed=i,author=info["actor"],source=info["package"],design=STAMP[i-1],
                base=pin(ref),check=pin(control),training=q["stamp"],code=grouped(digest),
                engine=str(torch.__version__),count=info["count"],projection=info["basis"]),ref


def adapted(h,i,cfg):
    d,info,control,q,_ = cpu.stamp(h,i)
    payload = obtain(d,"provider",info)
    base = cpu.Prefix(payload)
    readers = {}
    changes = {"joint":{}}
    for a in case.TRAINED:
        params,_,_,end,_ = cpu.artifacts(h,i,a,info,control)
        assert pin(end)==q["proof"]["trained"][a]
        net = restore(i,base,payload,{a:params},(a,a,STEPS),"cpu")
        assert fingerprint(net.state_dict())==q["proof"]["trials"][a]["model"]
        head = net.head
        def adapt(_,args):
            return (live.sensor.mapped(args[0],"middlecov"),*args[1:])
        head.register_forward_pre_hook(adapt)
        readers[a] = head
        changes[a] = params[STEPS]["adapter"]
        del net
    changes["body"] = changes["layer"]
    assert fingerprint(payload["projection"])==cfg["projection"]
    return readers,changes,payload["projection"]


def name(d,a,j,phase):
    assert a in ARMS and j in range(36) and phase in ("exam","repeat","check","state")
    target = d / (f"state_{a}_{j}.pt" if phase=="state" else f"{phase}_{a}_{j}.json")
    assert target.resolve()==target
    return target


def lookup(d,cfg,ref,a,j,phase):
    p = name(d,a,j,phase)
    entry = old.sealed(p)
    q = entry["proof"]
    assert (q["arm"],q["j"],q["config"])==(a,j,pin(cfg))
    x = deck(cfg["seed"])[j]
    assert q["task"]==pin(x) and q["snapshot"]==sha(name(d,a,j,"state"))
    assert len(q["history"])==len(q["contacts"])==len(x["turns"])
    if j in ref and a=="joint": assert pin((q["history"],q["checks"]))==ref[j]
    return entry


def visit(d,actor,m,p,a,j,x,receipt):
    history,marks,contacts = [],[],[]
    state = None
    for idx,(role,line) in enumerate(x["turns"]):
        if idx+1==len(x["turns"]):
            stamp,again = old.restore(name(d,a,j,"state"),state,receipt)
            if receipt is not None: state = again
        if m is None:
            z,state,scores = old.earlier.runline(actor.author,line,state)
            obs = None
        else:
            z,state,scores,obs = live.say(actor.author,m,p,line,state)
        history.append(z)
        contacts.append(obs)
        if role=="route": marks.append(old.earlier.examiner(actor.author,scores,x["endpoint"]))
    assert history[0]["before"] is None and len(marks)==int(bool(x["key"]))
    assert all(r["reply"]["state"]==t["before"] for r,t in zip(history,history[1:]))
    return dict(j=j,arm=a,task=pin(x),snapshot=stamp,history=history,checks=marks,contacts=contacts)


@torch.no_grad()
def run(h,i,phase):
    assert phase in ("check","exam","repeat")
    check = phase=="check"
    rev = phase=="repeat"
    step = -1 if rev else 1
    d = folder(h,i)
    cfg,ref = config(h,i)
    guard(d,time.monotonic())
    if not check: lookup(d,cfg,ref,"joint",0,"check")
    actor,rec = grouped(lambda:source.load(h,i,"joint"))
    assert rec["sha"]==cfg["source"] and cfg["author"]==identity(actor)
    readers,changes,p = adapted(h,i,cfg)
    for a in (("joint",) if check else ARMS[::step]):
        head = readers.get(a)
        before = fingerprint(head.state_dict()) if head is not None else "original"
        with cpu.placed(actor,changes[a]), old.sim.model.routed(actor.author.net,"slow"):
            fixed = identity(actor)
            assert (fixed==cfg["author"])==(a in ("joint","fixed"))
            for block in ([(0,)] if check else BLOCKS[::step]):
                start,spent = time.monotonic(),0.
                for j in block[::step]:
                    guard(d,start,spent)
                    dest = name(d,a,j,phase)
                    previous = lookup(d,cfg,ref,a,j,"exam")["proof"] if rev else None
                    if not dest.exists():
                        tick = time.monotonic()
                        out = visit(d,actor,head,p,a,j,deck(i)[j],previous["snapshot"] if rev else None)
                        value = dict(config=pin(cfg),active=fixed,reader=before,**out)
                        if rev:assert value==previous
                        if j in ref and a=="joint":assert pin((out["history"],out["checks"]))==ref[j]
                        save(dest,dict(proof=value,digest=pin(value),seconds=time.monotonic()-tick))
                    entry = lookup(d,cfg,ref,a,j,phase)
                    if rev:assert entry["proof"]==previous
                    spent+=entry["seconds"]
                    guard(d,start,spent)
                print("MIDSHIP",i,phase,a,block[0],round(spent,2),flush=True)
            assert identity(actor)==fixed
            if head is not None: assert before==fingerprint(head.state_dict())
        assert identity(actor)==cfg["author"]


if __name__=="__main__":
    setup()
    run(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2])
