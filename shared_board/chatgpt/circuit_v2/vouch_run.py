"""VOUCH. Frozen replay at the first request with readings before the write."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nameplate_measure as parent
from nameplate_measure import fit,read,save,pin,fingerprint,sha,torch,order,rows,cell
from byname_cell import LEVEL
from vouch_cases import c,case,data,SETS,PANELS,ALL,MIRRORS
from loom_counts import buckets
DECK="647b0c99c581f5ff75953e7e34184daf2a5e0d88d8553d3984d7c37c584f6367"


def scripts():
    return {**parent.scripts(),**{n:sha(Path(__file__).with_name(n+".py"))for n in ("vouch_cases","vouch_run")}}


def place(home,i):
    root=home/"v2vouch28"/str(i)
    assert i in (1,2,3)and root.resolve()==root and not any((q/".git").exists()for q in (root,*root.parents))
    return root


def restore(home,i):
    floor,_,s,meta=fit.parent(home,i)
    gate,end=fit.load(home,i,"vary")
    d=fit.path(home,i,"vary")
    f,=[v for v in rows("runs","nameplate")if v["arm"]=="vary"and v["seed"]==i]
    a,b=[read(d/(phase+".json"))for phase in ("exam","repeat")]
    v=a["result"]
    assert sha(d/"repeat.json")==f["replay"]and sha(d/"exam.json")==f["file"]
    assert pin(v)==f["exam"]==a["digest"]==b["digest"]and v==b["result"]
    assert v["scripts"]==parent.scripts() and f["fit"]==sha(d/"fit.json")
    assert end["mark"]["file"]==f["final"]and all(f[k]==v["config"][k]for k in meta)
    assert all(f[k]==z for k,z in meta.items())and fingerprint(gate.state_dict())==f["controller"]
    assert fingerprint(floor.state_dict())==f["model"]
    points=buckets([r for r in v["items"]if r["t"]==0],"dataset","panel","j")
    return floor,gate,s,f,v["roots"],points


def swapped(floor,gate,s,deck):
    n,={r["first"]for r in deck}
    memory=floor.initial(len(deck))
    subject=cell.empty(memory)
    for t in range(n+1):
        seen=s.lines([z["lines"][t]for z in deck])
        core,detail=cell.contact(floor,gate,memory,seen,subject,way="base",method="invite",check=True)
        after,(signals,_),(_,_,query),kept,_,marks,_=core
        if t==n:return memory,query,signals,detail,marks
        memory,subject=after,kept
    raise AssertionError()


def observe(i,deck,floor,s,entry,points,d,p):
    memory,q,_,detail,(action,y,_)=entry
    seen=s.lines([t["lines"][t["first"]]for t in deck])
    addr=floor.activity(seen)[0]
    powers=cell.resonance(addr,memory).masked_fill(~seen[2],0.)
    strength=cell.F.pad(powers,(1,0))
    which=y.argmax(1)
    # Same winner convention used by NAMEPLATE, slot zero is carried.
    selected=detail["focus"].topk(2,dim=1).indices[:,0]
    length,hops=cell.amount(detail["raw"])
    assert torch.equal(detail["raw"],cell.read(memory,q))
    assert torch.equal(length,detail["count"])and torch.isfinite(strength).all()
    assert strength.shape==y.shape==detail["focus"].shape and LEVEL==.55
    def ppm(x):return round(float(x)*1.e6)
    for j,trial in enumerate(deck):
        n=trial["first"]
        word=int(which[j])
        focus=int(selected[j])
        target=c.target(trial)
        assert seen[2][j,target-1]
        if p in PANELS:
            ref,=points[d,p,j]
            assert ref["site"]==word and ref["focus"]==focus and ref["depth"]==int(length[j])
        a,b,r=(strength[j,k]for k in (word,focus,target))
        other=strength[j].clone()
        other[target]=0.
        yield dict(seed=i,dataset=d,panel=p,j=j,target=pin(trial),intro=pin(trial["lines"][:n]),
           question=pin(trial["lines"][n]),label=pin(trial["label"]),slot=target,site=word,focus=focus,
           assigned=int(p not in ("unknown","replaced")),out=ppm(a),peak=ppm(b),ideal=ppm(r),
           distractor=ppm(other.max()),stronger=int(other.max()>r),depth=int(length[j]),
           **{f"read{k+1}":ppm(w)for k,w in enumerate(hops[j])},
           word=int(a>=LEVEL),competition=int(b>=LEVEL),chain=int(length[j]>=2),oracle=int(r>=LEVEL))


@torch.no_grad()
def run(home,i,stage):
    start=time.monotonic()
    d=place(home,i)
    d.mkdir(parents=True,exist_ok=True)
    def guard():
        assert time.monotonic()-start<3600 and shutil.disk_usage(home).free>17*2**30
        assert sum(z.stat().st_size for z in d.parent.rglob("*")if z.is_file())<512*2**20
    guard()
    assert pin(data())==DECK
    floor,gate,s,f,roots,points=restore(home,i)
    output={}
    rev=stage=="repeat"
    for dataset in order(SETS,rev):
        for panel in order(ALL,rev):
            guard()
            if panel in MIRRORS:
                deck=[case(dataset,panel,j)for j in range(48)]
                entry=swapped(floor,gate,s,deck)
            else:
                (deck,steps,r),_=parent.series(floor,gate,s,panel,dataset,"invite",[])
                assert pin(r)==roots[dataset][PANELS.index(panel)]
                entry=steps[0]
            output[dataset,panel]=list(observe(i,deck,floor,s,entry,points,dataset,panel))
    records=[z for b in SETS for p in ALL for z in output[b,p]]
    assert fingerprint(gate.state_dict())==f["controller"]and fingerprint(floor.state_dict())==f["model"]
    proof=dict(seed=i,parent=pin(f),scripts=scripts(),deck=DECK,roots=pin(roots),items=records)
    mark=pin(proof)
    if rev:assert read(d/"exam.json")["proof"]==proof
    file=d/(stage+".json")
    if file.exists():assert read(file)["proof"]==proof
    else:save(file,dict(proof=proof,stamp=mark,seconds=time.monotonic()-start))
    guard()
    print("VOUCH",i,stage,mark[:12],len(records),round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[2]in ("exam","repeat")
    for k in sys.argv[3:]:run(Path(sys.argv[1]),int(k),sys.argv[2])
