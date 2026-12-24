"""CROSSSEAT. Recompute crossings and both destinations offline from the original synthetic split."""
import sys,functools,random,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
from test_propername_public import table
STEPS=(100,8000,32000)
ORDER=840163
EXTRA=("left","right","blank")


def recipes(gru):
    return tuple(k for a in (("random","calibrated")if gru else
                   ("first","second","both","random","calibrated"))for k in (a,"flip_"+a))


@functools.lru_cache(None)
def decks(panel):
    deck=c.deck()
    assert panel in (1,2)
    practice=deck[0]
    learned={(x,y)for x,y,_ in practice}
    gold={(x,y):z for v in deck for x,y,z in v}
    cases=[]
    for x,y,z in deck[panel]:
        assert (x,y)not in learned
        items=[]
        for j,(xa,ya,za)in enumerate(practice):
            if xa!=x:continue
            for k,(xb,yb,zb)in enumerate(practice):
                if yb!=y:continue
                other=gold[xb,ya]
                assert x!=xb and y!=ya and z!=za and z!=zb and other!=za and other!=zb
                items.append((j,k,other,int((xb,ya)not in learned)))
        assert items
        cases.append(((x,y),z,items))
    return cases


def check_masks(part,a):
    gru=a in ("gru","plain")
    n=64 if gru else 128
    assert set(part)==set(recipes(gru))
    assert all(len(v)==n and set(v)==set("ab")for v in part.values())
    assert all(part[k].count("a")==n//2 for k in ("random","calibrated"))
    rng=set(random.Random(ORDER).sample(range(n),n)[:n//2])
    assert {j for j,v in enumerate(part["random"])if v=="a"}==rng
    for k in ("random","calibrated"):
        assert all(s!=t for s,t in zip(part[k],part["flip_"+k]))
    if not gru:
        for k,s in (("first","aa"),("second","bb"),("both","ab")):
            for name,code in ((k,s+"ab"),("flip_"+k,s+"ba")):
                assert part[name]=="".join(v*32 for v in code)


def counts(batch,panel):
    kind=batch[0]["kind"]
    dest=kind.startswith("flip_")
    practice=c.deck()[0]
    rows=decks(panel)
    assert len(batch)==len(rows)
    values=[]
    for j,(v,(_,z,pairs))in enumerate(zip(batch,rows,strict=True)):
        assert v["case"]==j
        normal=int(v["ordinary"]==c.SYMBOLS[z])
        out=[c.SYMBOLS.index(x)for x in v["answers"].replace(".","")]
        assert len(out)==len(pairs) and c.code(out)==v["answers"]
        hits=out.count(z)
        rev=sum(x==w[2]for x,w in zip(out,pairs))
        held=sum(w[3]for w in pairs)
        opposite=sum(x==w[2]and w[3]for x,w in zip(out,pairs))
        distinct=sum(w[2]!=z for w in pairs)
        clean=sum(x==w[2]and w[2]!=z for x,w in zip(out,pairs))
        left=sum(x==practice[w[0]][2]for x,w in zip(out,pairs))
        right=sum(x==practice[w[1]][2]for x,w in zip(out,pairs))
        mark=rev if dest else hits
        values.append((len(out),normal,hits,rev,held,opposite,distinct,clean,left,right,out.count(23),mark))
    n=len(values)
    total,own,hit,rev,held,oth,diff,clean,left,right,ties,_=map(sum,zip(*values))
    avg=math.fsum(v[-1]/v[0]for v in values)/n
    solid=sum(10*v[-1]>=9*v[0]for v in values)
    return dict(cases=n,pairs=total,ordinary=own,original=hit,reverse=rev,also_held=held,right_held=oth,
             distinct=diff,right_distinct=clean,left=left,right=right,ties=ties,ppm=round(1e6*avg),
             pooled_ppm=round(1e6*(rev if dest else hit)/total),solid=solid,
             every=sum(v[-1]==v[0]for v in values),high=int(avg>=.9),broad=int(5*solid>=4*n))


def grade(t):
    key=lambda v:(v["arm"],v["seed"])
    accepted={key(z)for z in t["fits"]if z["checked"]}
    main={(key(z),z["step"]):z["monitor_answers"].replace(".","")for z in table("grover","series")
          if z["step"]in STEPS}
    end={key(z):z["reserved_answers"].replace(".","")for z in table("grover","fits")}
    good={key(z):z["robust"]for z in table("grover","results")}
    masks=defaultdict(dict)
    for v in t["masks"]:
        masks[key(v),v["step"]][v["kind"]]=v["partition"].replace(".","")
    assert set(masks)=={(q,j)for q in accepted for j in STEPS}
    for (k,j),part in masks.items():check_masks(part,k[0])
    grouped=defaultdict(list)
    for v in t["data"]:grouped[key(v),v["step"],v["panel"],v["kind"]].append(v)
    assert set(grouped)=={(q,j,p,m)for q in accepted for j in STEPS for p in (1,2)
        for m in (*recipes(q[0]in ("gru","plain")),*EXTRA)}
    scores={}
    normal={}
    for (q,j,p,m),batch in sorted(grouped.items()):
        letters="".join(v["ordinary"]for v in batch)
        assert normal.setdefault((q,j,p),letters)==letters
        if p==1:assert letters==main[q,j]
        if p==2 and j==c.TOTAL:assert letters==end[q]
        s=counts(batch,p)
        scores[q,j,p,m]=s
        t["summary"].append(dict(arm=q[0],seed=q[1],step=j,panel=p,kind=m,**s))
    by=defaultdict(list)
    for q in sorted(accepted):
        x={}
        for m in ("first","second","both","calibrated","random"):
            if q[0]in ("gru","plain")and m in ("first","second","both"):
                x[m]=-1
                continue
            x[m]=int(all(scores[q,c.TOTAL,p,m]["high"]and scores[q,c.TOTAL,p,m]["broad"]
                    and scores[q,c.TOTAL,p,"flip_"+m]["high"]for p in (1,2)))
        ok=int(good[q]and x["first"]==x["second"]==1)
        t["verdicts"].append(dict(arm=q[0],seed=q[1],normal=good[q],separation=ok,**x))
        by[q[0]].append(ok)
    if len(by["rc"])==3:t["decision"].append(dict(replicated=int(sum(by["rc"])==3)))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for k in ("fits","masks","data"):t[k]=list(table("crossseat",k))
    assert t["fits"]
    grade(t)
    for k in ("summary","verdicts","decision"):assert list(table("crossseat",k))==t[k],k
    print("CROSSSEAT",len(t["fits"]),len(t["summary"]),t["verdicts"])
