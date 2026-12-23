"""Audit original versus revised contact decisions from the shareable measurements."""
from collections import defaultdict
from pathlib import Path
import sys
import csv
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quench_count import measure,complete


def read(name):
    out=[]
    folder=Path(__file__).resolve().parent/"metrics"
    for j,p in enumerate(sorted(folder.glob("quench_"+name+"_[0-9][0-9].csv")),1):
        assert p.name.endswith("_%02d.csv"%j)
        with p.open(encoding="utf8",newline="")as f:
            rows=[{k:int(v)if re.fullmatch("-?[0-9]{1,8}",v)else v for k,v in r.items()}for r in csv.DictReader(f)]
        assert 0<len(rows)<=384
        out+=rows
    return out


def test():
    assert sys.flags.isolated and not sys.flags.optimize
    import test_outturn_public as old
    prior={(r["seed"],r["panel"],r["case"],r["turn"]):r for r in old.data("turns")if r["arm"]=="revised"}
    t=defaultdict(list)
    t["turns"]=read("turns")
    profiles={(r["seed"],r["arm"]):r for r in read("profiles")}
    assert len(profiles)==len(read("profiles"))
    for (i,a),p in profiles.items():
        assert i in range(1,4)and a in ("drill","notice")
        assert p["interrupt"]==137507 and p["old_input"]!=p["interface"]and p["old"]!=p["policy"]
        assert p["activity"]==28581 and p["changed"]>0 and p["contact"]==275
    exams=read("exams")
    assert len(exams)*32==len(t["turns"])
    for x in t["turns"]:
        assert x["raw"]==int(x["silent"]and bool(x["active"]or x["extra"]))
        assert x["effect"]==int(x["silent"]and
                 x["applied"]+x["attempts"]+x["typed"]+x["submitted"]>0)
        if x["phase"]=="prior":
            v=prior[x["seed"],x["panel"],x["case"],x["turn"]]
            assert all(x[k]==v[k]for k in v if k!="arm")
    for a in ("drill","notice"):
        for i in (1,2,3):
            panels=[x for x in exams if x["seed"]==i and x["arm"]==a]
            if not panels:continue
            p=profiles[i,a]
            for r in panels:
                if r["phase"]!="prior":continue
                other,=[q for q in panels if q["panel"]==r["panel"]and q["phase"]=="revised"]
                assert r["policy"]==p["reference"]and other["policy"]==p["policy"]
                assert r["regular"]==other["regular"]and r["desk"]==other["desk"]
                measure(t,i,a,r["panel"])
        complete(t,a)
    assert len(t["compare"])*2==len(exams)
    for k in ("pairs","counts","compare","gate"):assert t[k]==read(k)
    print("QUENCH",len(profiles),"fits",len(exams)//2,"panel comparisons",len(t["turns"]),"turns",t["gate"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    test()
