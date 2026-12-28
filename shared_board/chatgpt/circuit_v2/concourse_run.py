"""CONCOURSE. Preserve the original weight file. Change two connections on loading."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import streetcar_run as base
import brasskey_live as test
from streetcar_run import model,torch,fingerprint,pin,save,sha,read,Desk,observe,controls,roll,direct
from concourse_cases import SETS,cases,check
from endcap_cell import Link

ROOT="v2concourse28"
DECK="adc22c1fff57e46db3270aab805dbda95289d56d2a5714284f7437aacb8e045a"


def folder(h,i):
    assert h.is_dir()and i in(1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(q.stat().st_size for q in (h/ROOT).rglob("*")if q.is_file())<3*2**30


def code():
    return dict(original=pin(base.code()),live=pin(test.code()),run=sha(Path(__file__)),
                cases=sha(Path(__file__).with_name("concourse_cases.py")))


class Entry(test.Language):
    reply=model.DesktopFree.reply


def connect(actor):
    old=actor.author
    assert actor.clock is old.clock
    z=old.net
    before=tuple(id(u)for u in z.parameters())
    actor.author=Entry(old,"both")
    actor.author.coupling="linked"
    z["treadle"]=Link(z.treadle,"forward").eval().requires_grad_(False)
    assert actor.author.clock is actor.clock and z is actor.author.net
    assert before==tuple(id(u)for u in z.parameters())
    assert sum(u.numel()for u in z.parameters())==model.WORDS and not any(u.requires_grad for u in z.parameters())
    return actor


def load(h,i):
    assert check(i)==DECK
    actor,rec,pixels,ref=base.load(h,i)
    return connect(actor),rec,pixels,ref


def isolate(actor,pixels,i):
    original=actor.origin()
    hand=actor.hand
    seen={}
    for name in SETS:
        for j,s in enumerate(cases(i,name)):
            for _,text,layout in s["turns"]:
                key=(text,layout["face"])
                if key in seen:continue
                desk=Desk(pixels,layout,text)
                answer=observe(hand.w,desk.frame(),original.working.impression)
                seen[key]=int(text==answer)
    probes=[]
    for k in ("earlier","fresh0","split0","return"):
        trial=cases(i,k)[0]
        proof=controls(actor,pixels,trial)
        _,q,info=trial["turns"][0]
        d=Desk(pixels,info,q)
        s=actor.origin()
        a,f,z=actor.step(d.frame(),s)
        assert z==q and f.arrivals==1 and f.working.speech is not None
        # An incoming owner signal has one leading edge, even when displayed twice.
        b,g,w=actor.step(d.frame(),f)
        assert w is None and g.arrivals==1
        probes.append((k,proof,fingerprint((torch.as_tensor(a),torch.as_tensor(b))),fingerprint(tuple(g.working.speech))))
    return dict(isolation=pin(probes),lens_words=len(seen),lens_correct=sum(seen.values()))


def execute(h,i,phase):
    assert phase in ("check","exam","repeat")
    start=time.monotonic()
    guard(h,start)
    actor,rec,pixels,ref=load(h,i)
    d=folder(h,i)
    d.mkdir(parents=True,exist_ok=True)
    identity=dict(seed=i,package=rec["sha"],source=rec["profile"]["source"],ref=ref,
                  model=fingerprint(actor.author.net.state_dict()),parent=rec["profile"]["model"],count=model.COUNT,
                  cases=DECK,code=code(),engine=str(torch.__version__))
    with model.routed(actor.author.net,"slow"):
        identity.update(isolate(actor,pixels,i))
        key=d/"check.json"
        if phase=="check":
            if not key.exists():save(key,identity)
            assert identity==read(key)
            print("CONCOURSE",i,"check",identity["isolation"],identity["lens_correct"],identity["lens_words"],
                  round(time.monotonic()-start,1),flush=True)
            return
        assert identity==read(key)
        reverse=phase=="repeat"
        def order(seq):return list(reversed(seq))if reverse else seq
        for name in order(SETS):
            task=cases(i,name)
            spent=0.
            for j in order(range(len(task))):
                before=time.monotonic()
                guard(h,before)
                dest=d/f"{name}_{phase}{j}.json"
                expected=d/f"{name}_exam{j}.json"
                assert dest.resolve()==dest
                if dest.exists():
                    record=read(dest)
                    p=record["proof"]
                    assert record["digest"]==pin(p)and p["identity"]==identity and p["task"]==pin(task[j])
                    if reverse:assert read(expected)["proof"]==p
                    spent+=record["seconds"]
                    assert spent<=3600
                    continue
                restart=d/f"{name}_restart.npz"if j==0 else None
                # The sequential actor can access neither the requested score nor a direct prediction.
                story=roll(actor,pixels,task[j],restart,reverse)
                locked=pin(story)
                independent=direct(actor,task[j])
                assert locked==pin(story)
                p=dict(index=j,panel=name,task=pin(task[j]),identity=identity,turns=story,control=independent)
                if reverse:assert read(expected)["proof"]==p,(name,j)
                elapsed=time.monotonic()-before
                save(dest,dict(proof=p,digest=pin(p),seconds=elapsed))
                spent+=elapsed
                print("CONCOURSE",i,phase,name,j,len(story),sum(u["ticks"]for u in story),
                   sum(u["submit"]for u in story),sum(u["issue"]!=0 for u in story),
                   sum(u["send"]==v["text"]and u["state"]==v["state"]for u,v in zip(story,independent)),
                   round(elapsed,2),round(spent,1),flush=True)
                assert spent<=3600
            assert fingerprint(actor.author.net.state_dict())==identity["model"]
            guard(h,time.monotonic())


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        for seed in sys.argv[3:]:execute(Path(sys.argv[1]),int(seed),sys.argv[2])
