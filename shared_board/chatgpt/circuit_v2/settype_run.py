"""SETTYPE. Replay ENDCAP through the frozen PLAYHOUSE desk, offline and CPU only."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import endcap_run as old
from endcap_run import parent,c,read,save,pin,sha,torch,fingerprint,Link,ANCESTRY,SETS,rows

MODES=("normal","forward")


def cases(i,d):
    assert i in (1,2,3) and d in SETS
    return c.old.plans(i) if d=="earlier"else c.histories(i,d)


def folder(h,i,m):
    assert i in (1,2,3)and m in MODES
    d=h/"v2settype28"/(m+str(i))
    assert h==h.resolve()and d==d.resolve()and not any((v/".git").exists()for v in (d,*d.parents))
    return d


def scripts():return {**old.scripts(),"settype_run":sha(Path(__file__))}


def limits(h):
    assert shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/"v2settype28").rglob("*")if p.is_file())<2**30


def source(h,i):
    rules=[r for r in rows("decision","endcap")if r["mode"]=="forward"]
    assert len(rules)==3 and all(q["entry"]and q["simulator"]for q in rules)
    base=parent.paths(h,i,ANCESTRY)
    r,=[q for q in rows("runs","endcap")if q["seed"]==i]
    p=old.path(h,i)
    x,y=[read(p/(s+".json"))for s in ("exam","repeat")]
    v=x["result"]
    assert v==y["result"]and pin(v)==r["exam"]==x["digest"]==y["digest"]
    assert v["profile"]==r["package"]==sha(base/"desk.pt")and v["model"]==r["model"]
    assert v["code"]==old.scripts()and r["repeat"]==sha(p/"repeat.json")
    assert v["panels"]==old.DECK==pin([c.histories(i,d)for d in SETS])
    prior={}
    for row in rows("times","playhousedesk"):
        if row["seed"]!=i or row["arm"]!=ANCESTRY:continue
        j=row["j"]
        a,b=[base/(s+str(j)+".json")for s in ("exam","repeat")]
        assert sha(a)==row["first"]and sha(b)==row["repeat"]
        past=read(a)["proof"]
        assert past==read(b)["proof"]and pin(past)==row["data"]
        prior[j]=past
    assert set(prior)==set(range(19))
    return r,prior,{(z["dataset"],z["mode"],z["j"],z["k"]):z for z in v["turns"]}


def check_refs(p,i,prior,before):
    j=p["index"]
    dataset=p["dataset"]
    m=p["identity"]["mode"]
    task=cases(i,dataset)[j]
    replies=p["control"]
    assert len(replies)==len(task["turns"])and 0<len(p["turns"])<=len(replies)
    if m=="normal"and dataset=="earlier":
        assert replies==prior[j]["control"]and p["turns"]==prior[j]["turns"]
    if dataset=="earlier"and j>=16:return
    for k,z in enumerate(replies):
        ref=before[dataset,m,j,k]
        assert ref["task"]==pin(task)
        assert z["stamp"]==ref["record"]and z["state"]==ref["trace"]
        assert (z["pieces"],z["attempts"],z["ended"])==(ref["ticks"],ref["attempt"],bool(ref["ended"]))


def measure(h,i,stage):
    assert stage in ("check","exam","repeat")
    rev=stage=="repeat"
    start=time.monotonic()
    def traverse(q):return list(q)[::-1]if rev else q
    limits(h)
    earlier,prior,ref=source(h,i)
    author,card=parent.load(h,i,ANCESTRY)
    assert card["hash"]==earlier["package"]
    source_net=author.author.net
    initial=fingerprint(source_net.state_dict())
    assert initial==earlier["model"]
    base=source_net.treadle
    pixels,digest=parent.atlas(h)
    c.validate(author.author.lex)
    for m in traverse(MODES):
        d=folder(h,i,m)
        d.mkdir(parents=True,exist_ok=True)
        source_net["treadle"]=Link(base,m)
        assert sum(p.numel()for p in source_net.treadle.parameters())==sum(p.numel()for p in base.parameters())
        stamp=dict(seed=i,mode=m,pack=card["hash"],atlas=digest,source=scripts(),exam=earlier["exam"],
                 data=pin([cases(i,k)for k in SETS]),isolation=parent.controls(author,pixels,cases(i,"earlier")[0]),
                 count=card["profile"]["count"],live=card["profile"]["live"])
        f=d/"check.json"
        if stage=="check":
            if not f.exists():save(f,stamp)
            assert stamp==read(f)
            print("SETTYPE",i,m,stage,stamp["isolation"][:12],round(time.monotonic()-start,1),flush=True)
            source_net["treadle"]=base
            continue
        assert stamp==read(f)
        for dataset in traverse(SETS):
            tests=cases(i,dataset)
            spent=0.
            for j in traverse(range(len(tests))):
                assert spent<3600
                limits(h)
                dest=d/(dataset+"_"+stage+str(j)+".json")
                expected=d/(dataset+"_exam"+str(j)+".json")
                if dest.exists():
                    existing=read(dest)
                    p=existing["proof"]
                    assert p["identity"]==stamp and p["index"]==j and p["dataset"]==dataset
                    assert pin(p)==existing["digest"]
                    check_refs(p,i,prior,ref)
                    if rev:assert read(expected)["proof"]==p
                    spent+=existing["seconds"]
                    continue
                began=time.monotonic()
                checkpoint=d/(dataset+"_held.npz")if j==0 else None
                sample=tests[j]
                logged=parent.roll(author,pixels,sample,checkpoint,rev)
                # Run the independent text control only once the entire scored
                # trajectory is finished and the outputs cannot be corrected.
                p=dict(index=j,dataset=dataset,identity=stamp,turns=logged,control=parent.direct(author,sample))
                check_refs(p,i,prior,ref)
                if rev:assert read(expected)["proof"]==p,(i,m,dataset,j)
                elapsed=time.monotonic()-began
                save(dest,dict(proof=p,digest=pin(p),seconds=elapsed))
                spent+=elapsed
                print("SETTYPE",i,m,stage,dataset,j,len(logged),sum(v["ticks"]for v in logged),
                      sum(v["submit"]for v in logged),sum(v["issue"]!=0 for v in logged),
                      round(elapsed,2),round(spent,1),flush=True)
            assert spent<=3600
        source_net["treadle"]=base
    assert fingerprint(source_net.state_dict())==initial
    limits(h)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        for seed in sys.argv[3:]:measure(Path(sys.argv[1]),int(seed),sys.argv[2])
