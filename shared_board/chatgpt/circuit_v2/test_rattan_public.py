"""Check restart evidence, scoring rules, comparisons, interventions and controls independently."""
from collections import Counter,defaultdict
import argparse
import csv
from pathlib import Path
import random
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rattan_totals as summary
from test_whetstone_public import load as previous

ROOT=Path(__file__).resolve().parent/"metrics"


def integer(v):
    return int(v) if re.fullmatch("-?[0-9]{1,9}",v)else v


def load(name):
    out=[]
    for q,file in enumerate(sorted(ROOT.glob(f"rattan_{name}_[0-9][0-9].csv")),1):
        assert file.name.endswith(f"_{q:02d}.csv")
        with file.open(encoding="utf8",newline="")as f:
            rows=[{k:integer(v)for k,v in row.items()if v!=""}for row in csv.DictReader(f)]
        assert 0<len(rows)<=600
        out.extend(rows)
    return out


def test():
    assert not sys.flags.optimize
    source=load("source")
    batches=load("batches")
    epochs=load("epochs")
    fits=load("fits")
    steps=load("steps")
    studies={(z["seed"],z["mode"]):z for z in source}
    assert studies and len(studies)==len(source)
    for (i,m),x in studies.items():
        assert i in (1,2,3)and m in ("tiny","full")
        assert x["periods"]==(2 if m=="tiny"else 128)
        assert x["changes"]==0 and x["markers"]>=1 and x["tested"]==192
        assert float(x["serial"])<=.003 and float(x["activity"])<=.001 and float(x["worst"])<2e-5
        assert x["params"]==(2*x["columns"]+130)*192
        a=[z for z in batches if z["seed"]==i and z["mode"]==m]
        rng=random.Random(17106749)
        picks=[64*j+8*k+n for j in range(16)for k,n in enumerate(rng.sample(range(8),8))]
        assert [r["source"]for r in a]==picks[:x["periods"]]
        assert [r["pos"]for r in a]==list(range(x["periods"]))
        if m=="full":assert Counter(j%8 for j in picks)=={q:16 for q in range(8)}
        f=[r for r in fits if r["seed"]==i and r["mode"]==m]
        assert len({r["permutation"]for r in f})<=1 and len({r["arm"]for r in f})==len(f)
        sensors={r["arm"]:r for r in load("sensors")if r["seed"]==i and r["mode"]==m}
        assert set(sensors)=={"pooled","linked"}
        for s in sensors.values():
            assert s["size"]==1562 and s["learnt"]==14371 and float(s["maximum"])<.001
            assert s["pieces"]==x["pieces"]and s["replies"]==x["replies"]and s["collect"]==x["collect"]
            if m=="tiny":assert s["future"]==s["parity"]==1 and s["tokens"]==384
        for r in f:
            s=sensors["pooled"if r["arm"]=="pooled"else "linked"]
            assert s["receipt"]==r["input"]and s["region"]==r["region"]
            assert r["author"]==x["author"]and r["initial"]==x["initial"]!=r["trained"]
            assert r["collection"]==x["collect"] and r["size"]==512 and float(r["rate"])==.006
            assert float(r["ear1"])==float(r["proposal1"])==0
            assert min(float(r[g])for g in ("ear2","proposal2","read1","read2"))>0
            by=lambda table:[v for v in table if v["seed"]==i and v["mode"]==m and v["arm"]==r["arm"]]
            trace=by(epochs)
            assert [v["epoch"]for v in trace]==list(range(1,9))
            assert [v["verified_restart"]for v in trace]==[0,0,1,0,0,0,0,0]
            assert trace[-1]["mass"]==r["trained"] and trace[-1]["loss"]==r["last"]
            for epoch in trace:
                a=[v for v in by(steps)if v["epoch"]==epoch["epoch"]]
                n=epoch["n"]
                assert n==x["pieces"] and epoch["steps"]==len(a)==(n+511)//512
                assert [z["batch"]for z in a]==list(range(len(a)))
                loss=sum(min(n-512*j,512)*float(z["loss"])for j,z in enumerate(a))/n
                assert abs(loss-float(epoch["loss"]))<1e-9
    exams=load("exam")
    detail=load("proofs")
    t=defaultdict(list,{k:load(k)for k in ("items","later","old","swaps")})
    assert len(detail)==38*len(exams)
    for row in t["items"]:
        assert row["triple"]==row["role"]*row["tool"]*row["signal"]*row["structure"]
        assert row["event"]==row["triple"]*row["any_stem"]>=row["rigorous"]
        assert row["full"]==row["short_all"]*row["event"]
        assert row["short_all"]==int(all(row[k]for k in summary.g.READS))
        assert row["copied"]<=row["lines"]
    for row in t["later"]:
        assert row["task"]==(row["withheld"]if row["edit"]=="cancel"else row["event"])
        assert row["whole"]==row["task"]*row["quiet1"]*row["quiet2"]*row["aside"]
        assert row["leak"]==(row["edit"]=="cancel")*(1-row["withheld"])
    for i in (1,2,3):
        arms=[a["arm"]for a in exams if a["seed"]==i]
        if not arms:continue
        assert tuple(arms)==tuple(a for a in summary.ORDER if a in arms)and arms[0]=="old"
        for a in arms:
            same=lambda x:x["seed"]==i and x["arm"]==a
            run,=[x for x in exams if same(x)]
            ref=studies[i,"full"]
            assert run["state"]==(28581 if a in ("old","live")else 30015) and run["author"]==ref["author"]
            assert run["extra"]==(ref["initial"]if a=="old"else next(x["trained"]for x in (previous("fits")if a=="live"else fits)if same(x)and x["mode"]=="full"))
            if a not in ("old","live"):
                restart,=[z for z in load("resume")if same(z)]
                assert restart["fields"]==14371 and restart["constants"]==209*4096
                first,=[x for x in detail if same(x)and x["form"]=="common"and x["d"]==x["part"]==0]
                assert first["before"]==restart["before"]and first["end"]==restart["after"]
            matches=[x for x in load("match")if same(x)]
            assert sum(x["n"]for x in matches)==96*(7+7+4)+128*4+96
            assert all(0<=x["pieces"]<=x["n"]and 0<=x["masking"]<=x["n"]for x in matches)
            b={(r["form"],r["j"],r["change"]):r for r in t["items"]if same(r)}
            assert len(b)==288 and sum(1 for r in t["old"]if same(r))==96
            twins={(r["form"],r["j"],r["change"],r["mode"]):r for r in t["swaps"]if same(r)}
            assert len(twins)==(864 if a in summary.EFFECT else 0)
            if a in summary.EFFECT:
                seq={(x["form"],x["d"],x["part"]):x for x in detail if same(x)and x["form"]in summary.g.CONDITIONS}
                assert len(seq)==24 and all(r["before"]==seq[f,d^1,p]["other"]for(f,d,p),r in seq.items())
                assert all(r["before"]==seq[f,d^2,p]["owner"]for(f,d,p),r in seq.items())
            for (f,j,d,k),r in twins.items():
                z=b[f,j,d]
                assert r["changed"]==int(z["fingerprint"]!=r["fingerprint"])
                assert r["spoiled"]==z["event"]*(1-r["event"])
                assert r["repaired"]==r["event"]*(1-z["event"])
                if k=="sham":assert not r["changed"] and r["event"]==z["event"]
            summary.panels(t,i,a)
        summary.paired(t,i,arms)
    for k in ("panels","intervention","interrupt","skills","compare","gates","decision"):
        assert t[k]==load(k),k
    print("RATTAN",len(studies),"sources",len(fits),"fits",len(exams),"exams",len(t["items"]),
          "stories",len(t["later"]),"interrupted",sum(x["meets"]for x in t["decision"]),"passes")


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--public",action="store_true",required=True)
    args.parse_args()
    test()
