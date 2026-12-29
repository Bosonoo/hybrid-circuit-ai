"""MARGINLINE. How many complete choices are recoverable by any shared cut, even in hindsight?"""
from pathlib import Path
from hashlib import sha256
from statistics import median_low
import sys,time,itertools,json,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from counterpoise import trial,profile,largest,AXES,rows,pin,buckets,test
from dialect_cases import KEYS,MODES,manifest
from livery_counts import masks,score


def align(i,ref,margins):
    output=[]
    q=list(manifest())
    assert len(margins)==len(ref)==len(KEYS)*len(MODES)
    keys=list(itertools.product(MODES,range(len(KEYS))))
    for (arm,k),r,v in zip(keys,ref,margins,strict=True):
        assert v["seed"]==r["seed"]==i and arm==r["arm"]==v["arm"]
        assert (r["frame"],r["separator"],r["pair"])==KEYS[k]and r["messages"]==q[k]
        assert v["which"]==k
        data=[[[v[f"{a}{j}d"],v[f"{a}{j}g"],v[f"{a}{j}l"]]for j in range(24)]for a in range(4)]
        assert pin(data)==r["result"]and all(r[t]==x for t,x in masks(data).items())
        block=[]
        for j,record in enumerate(zip(*data,strict=True)):
            obs={name+"_"+v0:n for name,c in zip(AXES,record,strict=True)
                 for v0,n in zip(("decision","gap","lead"),c,strict=True)}
            a,b,c,d=[t[2]for t in record]
            block.append(dict(pair=r["pair"],j=j,**trial(obs),go1=a,go2=c,
                        near=int(min(map(abs,(a,b,c,d)))<=1),quiet1=b,quiet2=d))
        tally=score([r])
        assert all(tally[x]==sum(u[x]for u in block)for x in ("both","specific","backwards","eligible"))
        output.extend(dict(arm=arm,frame=r["frame"],separator=r["separator"],**u)for u in block)
    return output


def upper(sample):
    s=profile(sample)
    best=s["max_joint"]
    byverb=sum(largest(v)for v in buckets(sample,"pair").values())
    byintro=sum(largest(v)for v in buckets(sample,"j").values())
    cutoff=max(o["lo"]for o in sample)
    clean=sum(t["hi"]>cutoff for t in sample)
    launched=sum(t["go1"]>cutoff for t in sample)+sum(t["go2"]>cutoff for t in sample)
    assert 0<=clean<=best<=byverb<=s["eligible"]and best<=byintro<=s["eligible"]
    # A direct check of every endpoint on each of the 144-case subsets. Use a sweep on pooled sets.
    if len(sample)==144:
        assert best==max(sum(t["lo"]<=k<t["hi"]for t in sample)for k in {x["lo"]for x in sample})
    return dict(**s,byverb=byverb,byopening=byintro,safe_limit=clean,safe_go=launched,
             near_zero=sum(t["near"]for t in sample),lowest_all_quiet=cutoff,
             median_low=median_low(x["lo"]for x in sample),median_high=median_low(x["hi"]for x in sample))


def panels(i,ref,group):
    per=[]
    for (arm,),entries in buckets(align(i,ref,group),"arm").items():
        for names in (("frame","separator"),("separator",),()):
            for _,sample in buckets(entries,*names).items():
                assert len(sample)=={0:3168,1:1584,2:144}[len(names)]
                per.append(dict(seed=i,arm=arm,frame=sample[0]["frame"]if "frame"in names else"all",
                    separator=sample[0]["separator"]if "separator"in names else"all",**upper(sample)))
    assert len(per)==len(MODES)*25
    return per


def verify():
    runs=list(rows("runs","marginline"))
    data=buckets(rows("leads","marginline"),"seed")
    ref=buckets(rows("phrases","dialect"),"seed")
    known={r["seed"]:r for r in rows("runs","dialect")}
    result=[]
    assert runs and set(data)=={(r["seed"],)for r in runs}and len(data)==len(runs)
    for r in runs:
        i=r["seed"]
        assert r["exam"]==known[i]["exam"]and r["repeat"]==known[i]["repeat"]
        assert r["input"]==known[i]["phrases"]==pin(ref[i,])and pin(data[i,])==r["output"]
        result.extend(panels(i,ref[i,],data[i,]))
    assert result==list(rows("summary","marginline"))
    for r in result:
        if r["arm"]==r["frame"]and r["arm"]in ("keep","retain")and r["separator"]=="period":
            print("MARGINLINE",*[r[k]for k in "seed arm specific both eligible max_joint safe_limit safe_go".split()])


def export(h):
    from report import output
    full=[];base=[];summary=[]
    assert h.is_dir()and h==h.resolve()and shutil.disk_usage(h).free>17*2**30
    refs=buckets(rows("phrases","dialect"),"seed")
    for origin in rows("runs","dialect"):
        i=origin["seed"]
        assert i in (1,2,3)
        d=h/"v2dialect29"/str(i)
        assert d.resolve()==d
        files=[d/(s+".json")for s in ("exam","repeat")]
        assert all(p.resolve()==p for p in files)
        assert sha256(files[1].read_bytes()).hexdigest()==origin["repeat"]
        a,b=[json.loads(p.read_bytes())for p in files]
        assert a["proof"]==b["proof"]and pin(a["proof"])==a["stamp"]==b["stamp"]==origin["exam"]
        values=a["proof"]["additional"]["blocks"]
        assert len(values)==len(KEYS)
        pack=[]
        for arm in MODES:
            for k,z in enumerate(values):
                assert z["lines"]==manifest()[k]
                q=z["observed"][arm]
                cols={f"{p}{j}{key}":v for p,array in enumerate(q)for j,r in enumerate(array)
                      for key,v in zip(("d","g","l"),r,strict=True)}
                assert len(cols)==288 and all(isinstance(v,int)for v in cols.values())
                pack.append(dict(seed=i,arm=arm,which=k,**cols))
        assert pin(refs[i,])==origin["phrases"]
        base.append(dict(seed=i,exam=origin["exam"],repeat=origin["repeat"],input=origin["phrases"],output=pin(pack)))
        summary.extend(panels(i,refs[i,],pack))
        full.extend(pack)
    assert base and len(full)*8192<256*2**20
    output("marginline_runs_001.csv",base)
    for j in range(0,len(full),792):output(f"marginline_leads_{j//792+1:03d}.csv",full[j:j+792])
    output("marginline_summary_001.csv",summary)


if __name__=="__main__":
    start=time.monotonic()
    assert not sys.flags.optimize and len(sys.argv)in (1,2)
    test()
    if len(sys.argv)>1:export(Path(sys.argv[1]))
    verify()
    assert time.monotonic()-start<300
