"""Recount LOOMR without loading a network. Earlier comparisons come from LOOM."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_counts as c

COURSES=("depth","permuted")


def original(k):
    return list(c.rows(k,"loom"))


def label(rows,q):
    return [dict(course=q,**row)for row in rows]


def grade(t):
    groups=defaultdict(list)
    orig={k:original(k)for k in ("items","prior","summary","runs")}
    index={(row["seed"],row["panel"]):row for row in orig["summary"]if row["arm"]=="normal"}
    base={(r["seed"],r["arm"]):r for r in orig["runs"]}
    scores={}
    results={}
    for q in COURSES:
        r=[v for v in t["runs"]if v["course"]==q]
        if not r:continue
        seeds={v["seed"]for v in r}
        assert len(r)==len(seeds)
        for i in seeds:
            source=base[i,"normal"]
            variant=next(a for a in r if a["seed"]==i)
            assert all(variant[n]==source[n]for n in ("parent","deck","steps","mask","panel_hash","clock"))
            assert variant["model"]!=source["model"]and variant["arm"]=="normal"
        data={}
        for k in ("items","prior"):
            a=[row for row in t[k]if row["course"]==q]
            assert len(a)==len(seeds)*(1056 if k=="items"else 192)
            b=[v for v in orig[k]if v["arm"]in ("pool","writer")and v["seed"]in seeds]
            data[k]=a+b
        interim=c.grade(data)
        for k,v in interim.items():
            groups[k]+=label([a for a in v if a.get("arm")not in ("writer","pool")],q)
        for row in interim["summary"]:
            if row["arm"]=="normal":scores[q,row["seed"],row["panel"]]=row
        for row in interim["gates"]:results[q,row["seed"]]=row
        for i in sorted(seeds):
            for p in c.PANELS:
                before=[a for a in orig["items"]if a["seed"]==i and a["panel"]==p and a["arm"]=="normal"]
                after=[a for a in data["items"]if a["seed"]==i and a["panel"]==p and a["arm"]=="normal"]
                assert len(before)==len(after)==96 and all(a["j"]==b["j"]for a,b in zip(before,after))
                for unit,bit in zip((*c.LABELS,"quiet"),(*c.BITS,448)):
                    gain=sum((~a["exact"]&b["exact"]&bit).bit_count()for a,b in zip(before,after))
                    drop=sum((a["exact"]&~b["exact"]&bit).bit_count()for a,b in zip(before,after))
                    groups["changes"].append(dict(course=q,seed=i,panel=p,unit=unit,
                         before=c.total(before,"exact",bit),after=c.total(after,"exact",bit),repairs=gain,spoils=drop))
    for seed in (1,2,3):
        if not all((q,seed)in results for q in COURSES):continue
        b=index[seed,"known"]["inferred"]
        p,d=(scores[q,seed,"known"]["inferred"]for q in ("permuted","depth"))
        def quiet(which,key):
            return sum((index[seed,k]if which=="none"else scores[which,seed,k])[key]for k in c.PANELS)
        row=dict(seed=seed,original=b,permuted=p,depth=d,change=d-b,benefit=d-p,
                 overall=results["depth",seed]["passed"],old=results["depth",seed]["retain"],
                 original_speech=quiet("none","unwanted"),speech=quiet("depth","unwanted"),
                 original_raw=quiet("none","unwanted_raw"),raw=quiet("depth","unwanted_raw"))
        row["specific"]=int(10*d>=9*192 and 100*(b-d)<=2*192 and row["speech"]<=row["original_speech"]
                            and row["raw"]<=row["original_raw"])
        groups["contribution"].append(row)
    scores0=groups["contribution"]
    a=sum(z["change"]for z in scores0)
    b=sum(z["benefit"]for z in scores0)
    gain=int(len(scores0)==3 and all(z["specific"]for z in scores0)and min(a,b)*100>=15*576)
    groups["decision"].append(dict(complete=len(scores0),change=a,benefit=b,improved=gain,
                     passed=int(gain and all(z["overall"]for z in scores0))))
    return groups


def test():
    t={k:list(c.rows(k,"loomr"))for k in ("runs","prior","items","lessons","curve")}
    calc=grade(t)
    for k,v in calc.items():assert v==list(c.rows(k,"loomr")),k
    practice=c.buckets(original("curve"),"seed","kind")
    trained=c.buckets(t["curve"],"seed","course")
    assert len(t["runs"])==len(t["lessons"])==len(trained)>0
    for (i,q),v in trained.items():
        a=practice[i,"joint"]
        assert len(a)==len(v)==2048
        for src,new in zip(a,v):
            assert all(src[k]==new[k]for k in ("step","digest","active","targets","references"))
            assert 0<=new["depth"]<=36 and 0<=new["positive"]<=36
        assert (len({r["signals"]for r in v})==1)==(q=="depth")
    print("LOOMR trials",len(trained),"anonymous new histories",len(t["items"]),calc["decision"][0])


if __name__=="__main__":
    assert not sys.flags.optimize
    test()
