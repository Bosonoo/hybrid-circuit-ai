"""Recount SEAFOLD steps, partitions and saved replay witnesses from public tables."""
import csv
import sys
import math
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"metrics"


def rows(key):
    paths=sorted(ROOT.glob("seafold_"+key+"_*.csv"))
    for j,p in enumerate(paths,1):
        assert p.name=="seafold_%s_%02d.csv"%(key,j)
        with p.open(newline="",encoding="utf8") as stream:
            record=list(csv.DictReader(stream))
            assert 1<=len(record)<=800
            yield from record


def hashed(r,keys):
    for k in keys.split():
        assert re.fullmatch("[0-9a-f]{64}",r[k]),k


def sane(r,keys):
    for k in keys.split():
        n=float(r[k])
        assert n>=0 and math.isfinite(n)


def key(r):
    return tuple(r[k]for k in ("batch","mode","arm"))


def main():
    assert not sys.flags.optimize
    packets=list(rows("sets"))
    assert packets
    for j,t in enumerate(packets,1):
        assert int(t["batch"])==j and t["seed"] in "123" and len(t["seed"])==1
        assert t["origin"]in ("trained","fresh")
        assert int(t["files"])==22+int(t["origin"]=="trained")
        hashed(t,"manifest modules method tests examples control supervision queries")
        assert t["examples"]!=t["control"]
        if int(t["archive_size"]):
            hashed(t,"packet")
            assert int(t["archive_size"])>=3*16*224*360*2
    attempts={}
    for t in rows("attempts"):
        k=key(t)
        assert k not in attempts and t["arm"]in ("aligned","shuffled","frozen")
        assert t["mode"] in ("course","timing")
        assert t["origin"]=="trained" or t["mode"]=="timing"
        assert all(x in ("0","1") for x in (t["pre"],t["fit"],t["exam"],t["replay"]))
        if t["arm"]!="frozen":
            assert t["pre"]>=t["fit"]>=t["exam"]
        assert t["exam"]>=t["replay"]
        attempts[k]=t
    runs={}
    for t in rows("runs"):
        k=key(t)
        assert k in attempts and k not in runs
        p=packets[int(k[0])-1]
        assert t["setup"]==p["manifest"] and t["seed"]==p["seed"]
        assert t["origin"]==p["origin"]
        assert t["state"]=="28197" and t["net"]=="52464160"
        assert t["hardware"] in ("cpu","cuda")
        assert t["panels"]==attempts[k]["panels"]==("1" if k[1]=="timing" else "18")
        assert int(t["ticks"])>0
        hashed(t,"source words clock proof raw_exam raw_repeat")
        sane(t,"generation again")
        if k[2]=="frozen":
            assert t["words"]==t["source"] and not int(t["touched"])
        else:
            assert t["words"]!=t["source"] and t["touched"]=="4524288"
            sane(t,"first last prepare fit peak_bytes median update_time")
            hashed(t,"receipt model checkpoint anchor original immutable")
            assert t["model"]!=t["original"]
            assert int(t["split"])==(1 if k[1]=="timing" else 60)
            assert int(t["updates"])==(11 if k[1]=="timing" else 360)
            assert int(t["iterations"])==int(t["updates"])+10
        runs[k]=t
    assert set(runs)=={k for k,t in attempts.items() if t["replay"]=="1"}
    steps={}
    for t in rows("steps"):
        hashed(t,"words")
        sane(t,"loss norm seconds")
        assert 0<=int(t["exact"])<=16
        assert key(t) in runs and t["phase"]in ("pre","fit")
        part=steps.setdefault((key(t),t["phase"]),{})
        step=int(t["step"])
        assert step not in part
        part[step]=tuple(t[k]for k in ("words","loss","norm","exact"))
    for k,t in runs.items():
        if k[2]=="frozen":
            assert (k,"pre")not in steps and (k,"fit")not in steps
            continue
        s,u=int(t["split"]),int(t["updates"])
        a,b=steps[k,"pre"],steps[k,"fit"]
        assert sorted(a)==list(range(1,s+11)) and sorted(b)==list(range(s+1,u+1))
        assert all(a[i]==b[i] for i in range(s+1,s+11))
        assert a[1][1]==t["first"] and b[u][1]==t["last"]
    brief={}
    for t in rows("pilot"):
        k=key(t)
        assert k in runs and k[1]=="timing"
        hashed(t,"panels start end")
        x=brief.setdefault(k,{})
        assert t["branch"] not in x
        x[t["branch"]]=t
        m=16 if t["branch"]=="sample" else 12
        assert int(t["n"])==12 and 0<=int(t["ended"])<=12
        assert 0<=int(t["blocked"])<=int(t["terms"])<=12*m
    assert set(brief)=={k for k in runs if k[1]=="timing"}
    assert all(set(x)=={"job","sample"} for x in brief.values())
    stories=list(rows("items"))
    groups=list(rows("summary"))
    keep=list(rows("controls"))
    real=[k for k in runs if k[1]=="course"]
    assert len(groups)==len(real)*2 and len(stories)==len(real)*192 and len(keep)==len(real)*96
    for k in real:
        for f in ("common","novel"):
            group,=[t for t in groups if key(t)==k and t["form"]==f]
            rows_f=[t for t in stories if key(t)==k and t["form"]==f]
            pairs={(int(z["j"]),int(z["change"])):z for z in rows_f}
            assert len(rows_f)==len(pairs)==96
            for what in ("success","complete","short_all","instant","delayed"):
                assert int(group[what])==sum(int(z[what])for z in rows_f)
                assert int(group["all_"+what])==sum(all(pairs[j,d][what]=="1"for d in range(4))for j in range(24))
    print("SEAFOLD verified",len(packets),len(runs),sum(len(r)for r in steps.values()),len(stories))


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    main()
