"""BANDMATE. Replay frozen CREWCALLR on the full crossed design.

python -I -B bandmate.py check
python -I -B bandmate.py exam
python -I -B bandmate.py repeat
python -I -B bandmate.py grade
python -I -B bandmate.py test
"""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import product,combinations
import sys,os,csv,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crewcall_cases as c
import report

COMBOS=list(product(range(1,4),("rc","gru")))
PAIRS=list(combinations(range(9),2))
GROUPS=[(p,t) for p in PAIRS for t in PAIRS if t[0]//3!=t[1]//3]
ROWS=[r for g in GROUPS for r in c.examples(g)]
PIN=c.seal(ROWS)
ORIG=c.families()
IND={q:j for j,(q,k)in enumerate(ROWS)}
ATTACHED={p:{t for a,b in ORIG[0] if p in a for t in b}for p in range(9)}
PARTNERS={p:{q for a,b in ORIG[0] if p in a for q in a} for p in range(9)}


def layout():
    assert c.check()==list(c.EXPECTED)or tuple(c.check())==c.EXPECTED
    assert len(ROWS)==len(IND)==15552 and len(GROUPS)==972
    assert all(len(v)==6 for v in ATTACHED.values())
    for x in range(9):
        assert PARTNERS[x]=={i for i in range(9)if ATTACHED[x]==ATTACHED[i]}
        assert len(PARTNERS[x])==3
    assert all(q in IND and ROWS[IND[q]]==(q,y)for deck in c.deck()for q,y in deck)
    for j in range(0,len(ROWS),2):
        (x,a),(z,b)=ROWS[j:j+2]
        assert x[:-1]==z[:-1]and x[-1:]+z[-1:]==(30,31)
        assert a[0]==b[0] and a[0]in x[0:3:2]
        assert a[-1]==b[-1]==c.END and len(a)==2 and len(b)==4


def primary():
    # Each row is the index of the who response. The event is at index + 1.
    triples=[]
    for j in range(0,len(ROWS),2):
        x,y=ROWS[j]
        a=y[0]
        m=2 if x[0]==a else 0
        b=x[m]
        tools={x[1]-9,x[3]-9}
        if b not in PARTNERS[a] or not tools<=ATTACHED[a]:continue
        f,=PARTNERS[a]-{a,b}
        def replace(v):
            q=(*x[:m],v,*x[m+1:])
            pos=IND[q]
            assert pos%2==0 and ROWS[pos][1]==y and ROWS[pos+1][1]==ROWS[j+1][1]
            assert sum(p!=r for p,r in zip(x,q))==1
            return pos
        for v in range(9):
            if v in PARTNERS[a] or not tools<=ATTACHED[v]:continue
            triples.append((j,replace(f),replace(v)))
    assert len(set(triples))==len(triples)==1296
    return triples


def measure(values):
    assert len(values)==len(ROWS)
    out=[c.unpack(v)for v in values]
    both={j:int(out[j]==ROWS[j][1] and out[j+1]==ROWS[j+1][1])for j in range(0,len(ROWS),2)}
    clean,local,across=zip(*primary())
    start=sum(both[x]for x in clean)
    result=[]
    for mode,changed in (("within",local),("across",across)):
        actor=Counter()
        spoils=repairs=success=remaining=0
        for j,k in zip(clean,changed,strict=True):
            spoils+=both[j]*(1-both[k])
            repairs+=(1-both[j])*both[k]
            success+=both[k]
            q,y=ROWS[k+1]
            winner=y[0]
            rival,=set(q[0:3:2])-{winner}
            if both[k]:continue
            proposed=out[k+1]
            remaining+=int(proposed[1:3]==y[1:3])
            for task,word in (("short",out[k][0]),("event",proposed[0])):
                tag="right"if word==winner else "other"if word==rival else "absent"if word<9 else "invalid"
                actor[task+"_"+tag]+=1
        assert success-start==repairs-spoils
        n=len(clean)
        fields={l+"_"+r:actor[l+"_"+r] for l in ("short","event") for r in ("right","other","absent","invalid")}
        assert sum(fields.values())==2*(n-success)
        result.append(dict(mode=mode,n=n,initial=len(set(clean)),distinct=len(set(changed)),
                      start=start,both=success,repaired=repairs,spoiled=spoils,retained_item=remaining,**fields))
    gap=result[1]["spoiled"]-result[0]["spoiled"]
    assert (len(set(clean)),len(set(local)),len(set(across)))==(432,432,648)
    return result,dict(n=n,correct=start,extra=gap,den=start,
        sensitive=int(start*10>=9*n and gap*5>=n),conditional=int(start*10>=9*n and gap*5>=start))


def panels(values):
    bins=defaultdict(list)
    for j,(p,t) in enumerate(GROUPS):
        label="within"if p[1]in PARTNERS[p[0]]else "across"
        shared=sum(v in ATTACHED[h]for h in p for v in t)
        idx=list(range(j*16,j*16+16))
        bins[label,str(shared)].extend(idx)
        bins[label,"any"].extend(idx)
    for key,arr in zip(c.SPLITS,ORIG,strict=True):
        bins[key,"source"]=[IND[q]for g in arr for q,k in c.examples(g)]
    for (mode,exposure),idx in sorted(bins.items()):
        yield dict(mode=mode,seen=exposure,**c.tally([ROWS[i]for i in idx],[values[i]for i in idx]))


def exam(folder,i,a,phase):
    import crewcallr_run as r
    torch=r.torch
    assert folder.is_absolute() and not any((p/".git").exists()for p in (folder,*folder.parents))
    assert shutil.disk_usage(folder).free>=17*2**30
    d=r.site(folder,i,a,"rich")
    t=time.monotonic()
    cfg,net,opt,*_=r.make(i,a,"rich")
    z=r.restore(d,cfg,net,opt,32000)
    fit=r.read(d/"fit.json")
    assert fit["config"]==cfg and z["tape"]==fit["tape"] and fit["curve"]==z["curve"]
    orig=r.read(d/"exam.json")
    assert orig["config"]==cfg and orig["proof"]==r.read(d/"repeat.json")["proof"]
    assert orig["proof"]["original"]==r.sha(d/"fit.json")
    model=r.digest(net.state_dict())
    net.requires_grad_(False).eval()
    order=list(range(len(ROWS)))
    if phase=="repeat":order.reverse()
    predicted=[-1]*len(ROWS)
    for k in range(0,len(order),432):
        idx=order[k:k+432]
        batch=torch.tensor([ROWS[j][0]for j in idx])
        for pos,v in zip(idx,r.generate(net,batch),strict=True):predicted[pos]=v
    assert model==r.digest(net.state_dict())
    for label,rows in zip(c.SPLITS,c.deck(),strict=True):
        assert [predicted[IND[q]]for q,_ in rows]==orig["proof"]["cases"][label]
    proof=dict(seed=i,arm=a,version=r.sha(Path(__file__)),rows=PIN,config=c.seal(cfg),net=model,
               source=r.sha(d/"exam.json"),fit=r.sha(d/"fit.json"),values=predicted)
    root=folder/f"v2bandmate{i}"/a
    root.mkdir(parents=True,exist_ok=True)
    if phase=="repeat":assert r.read(root/"exam.json")["proof"]==proof
    file=root/(phase+".json")
    if not file.exists():r.save(file,dict(proof=proof,elapsed=time.monotonic()-t))
    assert proof==r.read(file)["proof"]
    print("BANDMATE",i,a,phase,c.seal(proof),flush=True)


def read(name):
    rows=[]
    for f in sorted((report.HERE/"metrics").glob(name+"_???.csv")):
        with f.open(newline="",encoding="utf8")as src:rows.extend(csv.DictReader(src))
    assert rows
    return rows


def summary(groups):
    answers=defaultdict(list)
    for row in groups:
        key=int(row["seed"]),row["arm"]
        ans=answers[key]
        assert len(ans)==int(row["group"])*16
        ans.extend(int(row["r"+str(j)])for j in range(16))
    assert set(answers)==set(COMBOS)
    old=defaultdict(list)
    for r in read("crewcallr_cases"):
        if r["course"]!="rich"or r["split"]=="trained":continue
        store=old[int(r["seed"]),r["arm"],r["split"]]
        assert int(r["case"])==len(store)
        store.append(int(r["value"]))
    t=defaultdict(list)
    for i,a in COMBOS:
        values=answers[i,a]
        for lab,block in zip(c.SPLITS,c.deck(),strict=True):
            assert [values[IND[q]]for q,_ in block]==old[i,a,lab]
        key=dict(seed=i,arm=a)
        checks,effect=measure(values)
        t["matched"].extend(dict(**key,**v)for v in checks)
        t["decisions"].append(dict(**key,answers=c.seal(values),**effect))
        t["panels"].extend(dict(**key,**v)for v in panels(values))
    return t


def controls():
    layout()
    first=[sum(v*34**j for j,v in enumerate(y))for q,y in ROWS]
    assert measure(first)[1]["extra"]==0 and measure(first)[1]["correct"]==1296
    for j,(q,y)in enumerate(ROWS):
        if q[0]not in PARTNERS[q[2]]:
            first[j]+=(q[0]+q[2]-2*y[0])
    assert measure(first)[1]["extra"]==1296 and measure(first)[1]["sensitive"]==1
    print("BANDMATE deck",PIN)


def grade():
    tables=defaultdict(list)
    for i,a in COMBOS:
        d=Path(f"v2bandmate{i}")/a
        ex,rp=[report.read(d/f"{phase}.json") for phase in ("exam","repeat")]
        p=ex["proof"]
        assert p==rp["proof"] and p["seed"]==i and p["arm"]==a and p["rows"]==PIN
        assert p["version"]==report.hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        v=p.pop("values")
        tables["runs"].append(dict(**p,answers=c.seal(v),first=report.FILES[(d/"exam.json").as_posix()],
                   repeat=report.FILES[(d/"repeat.json").as_posix()],seconds=ex["elapsed"]+rp["elapsed"]))
        for j in range(972):
            tables["groups"].append(dict(seed=i,arm=a,group=j,**{"r"+str(k):v[j*16+k]for k in range(16)}))
    tables.update(summary(tables["groups"]))
    for k,rows in tables.items():
        for j in range(0,len(rows),972):
            report.output(f"bandmate_{k}_{1+j//972:03d}.csv",rows[j:j+972])


def test():
    reduced=summary(read("bandmate_groups"))
    for k,rows in reduced.items():
        assert [{key:str(v)for key,v in r.items()}for r in rows]==read("bandmate_"+k)
    fits=read("bandmate_runs")
    assert len(fits)==6
    for row,v in zip(fits,reduced["decisions"],strict=True):
        assert row["rows"]==PIN and int(row["seed"])==v["seed"]and row["arm"]==v["arm"]
        assert row["answers"]==v["answers"] and len(row["net"])==64 and float(row["seconds"])>0.
        print(v["seed"],v["arm"],v["correct"],v["extra"],v["sensitive"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    controls()
    (cmd,)=sys.argv[1:]
    if cmd in ("exam","repeat"):
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        for i,a in (COMBOS if cmd=="exam"else reversed(COMBOS)):exam(report.DATA,i,a,cmd)
    elif cmd=="grade":grade();test()
    elif cmd=="test":test()
    else:assert cmd=="check"
