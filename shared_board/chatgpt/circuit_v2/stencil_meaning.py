"""Change the sense of a single adjective on held, balanced directions. No fitting."""
from collections import Counter
from itertools import product
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
from stencil_cases import OPEN, LINKS, ARMS, pin, solo, words
from stencil_counts import rows,verify_one
from report import output

TERMS=("immediate","instant","urgent","early","eventual","final","none")
WORDS=("an immediate answer","an instant answer","an urgent answer","an early answer",
       "an eventual answer","a final answer","an answer")
PAIRS=tuple(zip(TERMS,WORDS))+(("other","an immediate answer"),
             ("pause","an answer"),("brief","an answer"),("neutral","an answer"))
OPPOSITE=dict(other="a pause",pause="an immediate pause",brief="a brief pause",neutral="a pause")
ROOT="v2stencilmeaning29"


def deck():
    data=[]
    for (name,opt),fmt,j,quiet in product(PAIRS,("skip","over"),range(4),range(2)):
        pair=(opt,OPPOSITE.get(name,"a quiet moment"))
        line=LINKS[int(fmt=="skip")].format(*pair[::1-2*quiet]).capitalize()+"."
        data.append((name,fmt,j,quiet,OPEN[j]+" "+line))
    assert len({q[-1]for q in data})==len(data)==176
    assert len(set(solo())&{q[-1]for q in data})==8
    for x,y in zip(data[::2],data[1::2],strict=True):
        assert x[:3]==y[:3] and sorted(words(x[-1]))==sorted(words(y[-1]))
    return data


def counts(trials):
    assert trials
    result=[]
    for i in sorted(set(r["seed"]for r in trials)):
        old={(r["arm"],r["j"]):r["decision"]for r in rows("singles","stencil")if r["seed"]==i}
        for a in ARMS:
            group=[q for q in trials if q["seed"]==i and q["arm"]==a]
            unique={}
            for j,(r,(term,form,opener,quiet,q)) in enumerate(zip(group,deck(),strict=True)):
                assert (r["n"],r["text"],r["kind"],r["form"],r["opening"],r["quiet"])==(j,pin(q),term,form,opener,quiet)
                chosen=r["choice"]
                assert r["hit"]==int(chosen==quiet)
                verify_one([chosen,r["lead"],r["gap"]],[r[f"p{k}"]for k in range(4)])
                if q in solo():assert old[a,solo().index(q)]==chosen
                unique[term,form,opener,quiet]=chosen
            assert len(unique)==len(deck())
            for (term,_),form in product(PAIRS,("skip","over")):
                col=lambda t:[unique[t,form,j,y]for j,y in product(range(4),range(2))]
                modes=col(term)
                base=col("immediate")
                if i==1 and form=="skip":assert base==[2]*8
                count=Counter(modes)
                result.append(dict(seed=i,arm=a,kind=term,form=form,answer=count[0],wait=count[1],
                    first=count[2],last=count[3],correct=sum(q==j%2 for j,q in enumerate(modes)),
                    pairs=sum(modes[j:j+2]==[0,1] for j in range(0,len(modes),2)),
                    removed=sum(x==2 and y!=2 for x,y in zip(base,modes,strict=True)),
                    added=sum(x!=2 and y==2 for x,y in zip(base,modes,strict=True))))
    return result


def verify():
    data=list(rows("cases","stencilmeaning"))
    assert len(data)==len(ARMS)*len(deck())*len({r["seed"]for r in data})
    summary=counts(data)
    assert summary==list(rows("scores","stencilmeaning"))
    for i in sorted(set(r["seed"]for r in summary)):
        evidence=[]
        for a in ARMS:
            part=[r for r in summary if r["seed"]==i and r["arm"]==a]
            take=lambda s,k:[z[k]for z in part if z["kind"]==s]
            print("WORD",i,a,take("immediate","first"),take("instant","removed"),
                  take("instant","pairs"),take("final","last"),take("pause","first"),take("brief","first"))
            if a in ("parent","choice"):evidence.extend(take("instant","removed"))
        print("WORD narrow comparison",i,len(evidence)==4 and min(evidence)>=6)


def run(h,i,phase):
    import stencil_run as source
    from stencil_material import fingerprint,sha,torch,read,save,observations,origin
    source.setup()
    assert phase in ("exam","repeat") and i in (1,2,3)
    t=time.monotonic()
    home=source.folder(h,i)
    d=h/ROOT/str(i)
    assert d.resolve()==d and not any((v/".git").exists() for v in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    def guard():
        source.guard(d,t,limit=3600)
        assert sum(p.stat().st_size for p in d.iterdir())<16*2**20
    guard()
    original=source.recall(home,"exam")["proof"]
    assert original==source.recall(home,"repeat")["proof"]
    expected=original["config"]
    cfg=origin(h,i)
    assert cfg==expected["cfg"]
    proto,base=source.fit.parent(h,i,cfg)
    models={"parent":proto}
    assert pin(base)==expected["models"]["parent"]["receipt"]
    for a in source.cases.TRAIN:
        slot=source.folder(h,i,a)
        note=read(slot/"fit.json")
        assert pin(note)==expected["models"][a]["receipt"]
        record=source.fit.restore(slot,1024,note["cfg"],note)
        net=copy.deepcopy(proto)
        net.load_state_dict(record["net"],strict=True)
        models[a]=net.eval().requires_grad_(False)
    assert all(fingerprint(net.state_dict())==expected["models"][a]["weights"]for a,net in models.items())
    prefix,sensor=source.reader(h,i,cfg)
    actor,receipt=source.source.load(h,i,"joint")
    assert source.identity(actor)==cfg["actor"] and receipt["sha"]==cfg["file"]
    assert original["observer"]==fingerprint((prefix.state_dict(),sensor.state_dict()))
    items=[x[-1]for x in deck()]
    with torch.no_grad():
        packet=source.pack(actor.author,items)
        direct=source.check(sensor,prefix,actor.author,items,packet,models)
        assert source.identity(actor)==cfg["actor"]
        del actor
        batches=packet["index"].split(32)
        logs=[None]*len(batches)
        for j in list(range(len(logs)))[::-1 if phase=="repeat"else 1]:
            obs=observations(prefix,sensor,packet,batches[j])
            assert not obs[0][:,:,39].count_nonzero()
            log={}
            for a,model in models.items():
                v=model(obs)[0]
                log[a]=(source.choose(v).tolist(),(v*1.e6).round().long().tolist())
            logs[j]=fingerprint(obs),log
            guard()
    result=[]
    for a in ARMS:
        for n,(kind,form,op,quiet,q)in enumerate(deck()):
            j,b=divmod(n,32)
            z,p=logs[j][1][a]
            chosen,lead,gap=z[b]
            if q in solo():assert original["panels"]["solo"]["choices"][a][solo().index(q)][0]==chosen
            result.append(dict(seed=i,arm=a,n=n,kind=kind,form=form,opening=op,quiet=quiet,text=pin(q),
                choice=chosen,lead=lead,gap=gap,hit=int(quiet==chosen),**{f"p{k}":score for k,score in enumerate(p[b])}))
    proof=dict(deck=pin(deck()),items=result,features=[z[0]for z in logs],control=direct,actor=pin(expected),
               parent=pin(original),code=sha(Path(__file__)))
    if phase=="repeat":assert read(d/"exam.json")["proof"]==proof
    path=d/(phase+".json")
    assert path.resolve()==path
    if not path.exists():save(path,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-t))
    assert read(path)["proof"]==proof
    print("WORD",i,phase,len(result),pin(proof),round(time.monotonic()-t,2))
    guard()


def collect(h):
    data=[]
    info=[]
    for i in (1,2,3):
        d=h/ROOT/str(i)
        assert d.resolve()==d
        if not (d/"repeat.json").is_file():continue
        import json,hashlib
        x,y=[json.loads((d/(phase+".json")).read_bytes())for phase in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"] and pin(p)==x["digest"]==y["digest"]
        assert p["code"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest() and p["deck"]==pin(deck())
        data.extend(p["items"])
        info.append(dict(seed=i,trace=x["digest"],deck=p["deck"],model=p["actor"],control=pin(p["control"]),
                  features=pin(p["features"]),original=p["parent"],code=p["code"],readout=pin(p["items"]),
                  ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
    score=counts(data)
    for n in range(0,len(data),440):output(f"stencilmeaning_cases_{n//440+1:03d}.csv",data[n:n+440])
    output("stencilmeaning_runs_001.csv",info)
    output("stencilmeaning_scores_001.csv",score)
    verify()


if __name__=="__main__":
    if sys.argv[1]=="verify":verify()
    elif sys.argv[1]=="report":collect(Path(sys.argv[2]))
    elif sys.argv[1]=="cases":print(len(deck()),pin(deck()))
    else:run(Path(sys.argv[2]),int(sys.argv[3]),sys.argv[1])
