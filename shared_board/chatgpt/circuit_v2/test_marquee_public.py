"""Check MARQUEE optical, request and joint response counts without weights."""
from pathlib import Path
import csv
import sys


def table(kind):
    root=Path(__file__).resolve().parent/"metrics"
    return [r for p in sorted(root.glob("marquee_"+kind+"_*.csv"))for r in csv.DictReader(p.open(encoding="utf8"))]


def key(row):
    return row["author"],row["seed"],row["face"]


def check():
    inputs=table("inputs")
    items=table("items")
    panels=table("panels")
    fits=table("fits")
    assert fits and len(set(map(key,fits)))==len(fits)
    assert len(inputs)==len(fits)*216 and len(items)==len(inputs)*3 and len(panels)==len(fits)*6
    for fit in fits:
        sources={int(z["index"]):z for z in inputs if key(z)==key(fit)}
        assert len(sources)==216 and len(set(z["paired"]for z in sources.values()))==216
        response={}
        for index,w in sources.items():
            assert w["paired"]==w["hidden"]==w["clean"]and w["frame"]!=w["altered"]
            assert w["withheld"]=="5" and len(w["hidden"])==64
        for arm in ("naked","paired","clean"):
            rows=[z for z in items if key(z)==key(fit)and z["arm"]==arm]
            assert len(rows)==216 and set(int(z["index"])for z in rows)==sources.keys()
            response[arm]=rows
            for z in rows:
                w=sources[int(z["index"])]
                assert (z["form"],z["j"],z["q"],z["d"])==(w["form"],w["j"],w["task"],w["change"])
                assert int(z["eye"])==int(w[arm]==w["clean"])
                if z["story"]=="1":
                    assert int(z["correct"])==int(all(z[x]=="1"for x in ("structure","role","tool","signal")))
                    assert int(z["linked"])==int(z["correct"])*int(z["stem"])
                else:assert (z["reply"]==z["answer"])==(z["correct"]=="1")
        clean={z["index"]:z for z in response["clean"]}
        for t in response["paired"]:
            assert all(t[k]==v for k,v in clean[t["index"]].items()if k!="arm")
        def good(z):return z["correct"]=="1"
        def total(k):return sum(good(z)for z in response[k]if z["form"]!="retained" and z["q"]!="0")
        mine=[x for x in panels if key(x)==key(fit)]
        assert len({(r["arm"],r["form"])for r in mine})==6
        for row in mine:
            arm=row["arm"]
            form=row["form"]
            block=[x for x in response[arm]if x["form"]==form]
            story=[z for z in block if z["q"]=="0"]
            facts=[z for z in block if z["q"]!="0"]
            old=[z for z in response[arm]if z["form"]=="retained"]
            assert (len(story),len(facts),len(old))==(24,72,24)
            assert {(int(x["j"]),int(x["q"]),int(x["d"]))for x in block}=={(j,k,d)for j in (0,6,7,10,14,17)for k in range(4)for d in range(4)}
            worlds=set(z["j"]for z in facts)
            groups=sum(all(good(z)for z in facts if z["j"]==j)for j in worlds)
            all16=sum(all(good(z)for z in block if z["j"]==j)for j in worlds)
            combined=sum(all(good(z)for z in block if z["j"]==j and z["d"]==d)for j in worlds for d in "0123")
            lost=sum(z["prior"]=="1"and not good(z)for z in old)
            stop=sum(good(z)for z in old if z["q"]=="3")
            gain=total(arm)-total("naked")
            cnt=dict(answered=sum(map(good,facts)),stories=sum(map(good,story)),
                  structure=sum(int(z["structure"])for z in story),compatible=sum(int(z["linked"])for z in story),
                  old=sum(map(good,old)),eye=sum(v["eye"]=="1"for v in response[arm]),
                  groups=groups,all16=all16,combined=combined,old_stop=stop,lost=lost,gain=gain)
            ok=(arm=="paired"and cnt["answered"]>=65 and cnt["structure"]>=20 and cnt["stories"]>=12
               and cnt["eye"]==216 and groups>=3 and gain>=36 and not lost and stop==6)
            assert all(int(row[k])==v for k,v in cnt.items())and int(row["passed"])==int(ok)
    print("MARQUEE",len(fits),"authors",len(inputs),"messages",len(items),"outputs",sum(int(z["passed"])for z in panels),"passing panels")


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]and not sys.flags.optimize
    check()
