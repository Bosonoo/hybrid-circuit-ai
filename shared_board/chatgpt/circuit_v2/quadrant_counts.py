"""QUADRANT. Compare four requests when either quote can change independently."""
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from livery_counts import rows,pin,buckets
import fresnel_counts as first
import contralto_counts as varied
from report import output

PATTERNS=("always_reply","either","p0010","live","p0100","rival","p0110","both",
          "p1000","p1001","opposite_rival","p1011","opposite_live","p1101","p1110","always_quiet","route")
WEIGHTS=((1,1,1,1),(1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1))
SIDE=tuple(product(range(2),repeat=2))


def one(x):
    # (0,0) and (1,1) are agreement, middle two are conflicts.
    assert len(x)==4 and all(r[0]in range(4)and r[1]>=0 and type(r[2])is int for r in x)
    result=tuple(r[0]for r in x)
    tag=PATTERNS[16 if max(result)>1 else sum(v<<(3-i)for i,v in enumerate(result))]
    lead=[r[2]for r in x]
    contrast=[sum(a*b for a,b in zip(w,lead))for w in WEIGHTS]
    # Integral millionths, no division before ordering or sign tests.
    assert all(4*lead[i]==sum(c*w[i]for c,w in zip(contrast,WEIGHTS))for i in range(4))
    assert sum(c*c for c in contrast)==4*sum(t*t for t in lead)
    a,b,c,d=result
    center,active,rival,pair=contrast
    return dict(pattern=tag,harm=(c!=1)+(d!=1),miss=(a!=0)+(b!=0),
          agrees=(a==0)+(d==1),conflicts=(b==0)+(c==1),
          conflict=int(b==0 and c==1),agreement=int(a==0 and d==1),
          reacts_live=(a!=c)+(b!=d),reacts_other=(a!=b)+(c!=d),
          good=int(lead[0]>lead[2]and lead[1]>lead[3]),both_below=int(lead[0]<lead[2]and lead[1]<lead[3]),
          tie=int(lead[0]==lead[2]or lead[1]==lead[3]),
          bias=center,active=active,rivalry=rival,interaction=pair,
          larger=int(abs(active)>abs(rival)),larger_rival=int(abs(active)<abs(rival)))


def compress(v):
    assert v
    hist=Counter(x["pattern"]for x in v)
    count=dict(groups=len(v),**{k:hist[k]for k in PATTERNS})
    assert len(v)==sum(count[t]for t in PATTERNS)
    count.update({k:sum(r[k]for r in v)for k in v[0]if k!="pattern"})
    assert count["agrees"]+count["conflicts"]+count["harm"]+count["miss"]==4*len(v)
    assert count["agreement"]>=count["live"] and count["conflict"]>=count["live"]
    return count


def blocks(source,keys,text):
    assert len(source)==len(keys)
    seen={}
    for index,((f,c,k),r)in enumerate(zip(keys,source,strict=True)):
        if "panel"in r:assert r["text"]==pin(text(f,c,k))and r["index"]==index
        else:assert (r["frame"],r["view"],r["kind"])==(f,c,k)and r["messages"]==pin(text(f,c,k))
        y=first.unpack(r)
        for j,(op,m,t)in enumerate(first.EVAL):
            for n in range(4):
                u=n%2
                v=u^int(k=="conflict")
                slot=f,op,first.FAMILIES[m],c,t,n//2,u,v
                assert slot not in seen
                seen[slot]=y[n][j]
    assert len(seen)==len(keys)*96
    return {k[:-2]:one([seen[k[:-2]+j]for j in SIDE])for k in seen if k[-2:]==(0,0)}


def summarise(data,reference,selected,tags):
    sub={k:r for k,r in data.items()if k[0]in selected}
    assert len(sub)==96*len(selected)
    b=defaultdict(list)
    audit=defaultdict(list)
    for (f,j,m,s,t,n),r in sub.items():
        audit[f,j,m].append(r)
        for k,v in (("total","all"),("frame",f),("command",m),("punctuation",s),("live_position","first"if n else"last")):
            b[k,v].append(r)
    assert len(audit)==len(reference)==12*len(selected)
    for x in reference:
        values=audit.pop((x["frame"],x["opening"],x["family"]))
        a=compress(values)
        assert a["groups"]==8 and int(a["live"]==8)==x["complete"]
        for k,g in (("harm","quiet_failed"),("miss","go_missed"),("agrees","agree_correct"),
                    ("conflicts","conflict_correct"),("reacts_other","rival_changed")):
            assert a[k]==x[g]
    assert not audit
    result=[dict(**tags,axis=k,level=v,**compress(items))for (k,v),items in b.items()]
    order=Counter()
    for key,r in sub.items():
        if key[-1]!=0:continue
        a=r["pattern"];c=sub[key[:-1]+(1,)]["pattern"]
        order[a,c]+=1
    pairs=[dict(**tags,last=k,first=m,n=v)for (k,m),v in sorted(order.items())]
    assert sum(r["n"]for r in pairs)==48*len(selected)
    return result,pairs


def generate():
    from fresnel_cases import KEYS,task,FRESH
    from contralto_cases import held,KEYS as extended
    tables=dict(proofs=[],summary=[],positions=[])
    baseline={}
    for source,study in (("fresnel",first),("contralto",varied)):
        runs=list(rows("runs",source))
        if not runs:continue
        for run in runs:
            start=time.monotonic()
            i=run["seed"]
            raw={k:[r for r in rows(k,source)if r["seed"]==i]for k in study.RAW}
            assert raw["runs"]==[run]
            measured=study.total(raw)
            cases=measured["cases"]
            assert cases==[r for r in rows("cases",source)if r["seed"]==i]
            for a in study.ARMS:
                x=[z for z in raw["items"]if z["arm"]==a]
                if source=="fresnel":
                    decks=[("transfer",KEYS,task,x)]
                else:
                    decks=[("transfer",KEYS,task,x[3:51]),("fresh",extended,held,x[51:])]
                for deck,keys,fn,items in decks:
                    d=blocks(items,keys,fn)
                    proof=pin([[*k,*v.values()]for k,v in sorted(d.items())])
                    if source=="fresnel"and a=="middlecov":baseline[i]=proof
                    if source=="contralto"and a=="original"and deck=="transfer":
                        assert proof==baseline[i]
                    intro={k[0]for k in keys}
                    split=[("reference",intro-set(FRESH)),("transfer",set(FRESH))]if deck=="transfer"else[("fresh",intro)]
                    tags=dict(study=source,seed=i,arm=a)
                    tables["proofs"].append(dict(**tags,panel=deck,groups=len(d),source=pin(items),recount=proof))
                    for panel,frames in split:
                        refs=[r for r in cases if r["arm"]==a and r["frame"]in frames and r.get("panel",deck)==deck]
                        t,p=summarise(d,refs,frames,dict(**tags,panel=panel))
                        tables["summary"].extend(t)
                        tables["positions"].extend(p)
            assert time.monotonic()-start<600
    assert baseline
    return tables


def test():
    v=[]
    for raw in product(range(2),repeat=4):
        scored=one([(k,300,300*(1-2*k))for k in raw])
        assert scored["harm"]+scored["miss"]==sum(t!=i//2 for i,t in enumerate(raw))
        v.append(scored)
    assert v[3]["pattern"]=="live" and v[3]["good"] and v[3]["active"]==1200
    assert v[5]["pattern"]=="rival" and not v[5]["good"]and v[5]["rivalry"]==1200
    assert v[10]["pattern"]=="opposite_rival" and v[10]["conflict"]and not v[10]["agreement"]
    assert v[12]["pattern"]=="opposite_live"and v[12]["both_below"]
    assert v[7]["pattern"]=="both"and v[1]["pattern"]=="either"
    assert all(compress(v)[k]==1 for k in PATTERNS[:-1])
    t=one([(k,0,0)for k in (2,0,1,1)])
    assert t["tie"]and not t["good"]and t["pattern"]=="route"and t["miss"]==1
    print("QUADRANT all binary outcomes, role permutation, tied route and signs checked")


def main():
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[1:]in (["test"],["collect"],["verify"])
    test()
    if sys.argv[1]=="test":return
    for key,values in generate().items():
        assert values
        if sys.argv[1]=="collect":
            for j in range(0,len(values),512):
                output(f"quadrant_{key}_{1+j//512:03d}.csv",values[j:j+512])
        assert list(rows(key,"quadrant"))==values
        print("QUADRANT",key,len(values),pin(values)[:16])


if __name__=="__main__":main()
