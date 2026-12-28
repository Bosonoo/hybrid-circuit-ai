"""BANDSTAND. Separated synthetic owner, no host motor calls. Seal the free run before reading it."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bandstand_pack as pack
import streetcar_cell as model
from bandstand_pack import folder,guard,read,pin,sha,save,torch,fingerprint,DECK
from bandstand_cases import cases,check,SETS
from reed_run import roll,direct,controls,Desk,atlas
from foldoutr_cell import observe


def code():
    return dict(pack=pin(pack.code()),run=sha(Path(__file__)))


def load(h,i):
    d=folder(h,i)
    rec=read(d/"sealed.json")
    hdr=rec["profile"]
    assert hdr["seed"]==i and hdr["deck"]==DECK==check(i)and hdr["code"]==pack.code()
    assert hdr["count"]==model.COUNT and (d/"desk.pt").stat().st_size==rec["bytes"]
    actor=model.load(d/"desk.pt",rec["sha"])
    assert fingerprint(actor.author.net.state_dict())==hdr["model"]
    assert actor.author.net.switchplate.kind=="last"
    pixels,ref=atlas(h)
    return actor,rec,pixels,ref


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
    for k in ("earlier","fresh0","split0","return","pagedirect0","pagecancel0"):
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


def execute(h,i,phase,panels):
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
            print("BANDSTAND",i,"check",identity["isolation"],identity["lens_correct"],identity["lens_words"],
                  round(time.monotonic()-start,1),flush=True)
            return
        assert identity==read(key)
        reverse=phase=="repeat"
        def order(seq):return list(reversed(seq))if reverse else seq
        assert len(set(panels))==len(panels)and set(panels)<=set(SETS)
        for name in order(panels if panels else SETS):
            task=cases(i,name)
            spent=0.
            begin=time.monotonic()
            for j in order(range(len(task))):
                before=time.monotonic()
                guard(h,before)
                assert time.monotonic()-begin<3600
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
                print("BANDSTAND",i,phase,name,j,len(story),sum(u["ticks"]for u in story),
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
        execute(Path(sys.argv[1]),int(sys.argv[3]),sys.argv[2],sys.argv[4:])
