"""Verify frozen endpoints and report WILLOW masks without disclosing the response tapes."""
import math
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import wicker_cases as c
import willow_totals as t

ROOT=report.DATA.resolve()
HERE=Path(__file__).resolve().parent


def digest(p):return c.sha(p.read_bytes())
def read(p):return report.read(p.relative_to(ROOT))


def gather(data,i,a):
    d=ROOT/f"v2willow{i}"/a
    old=ROOT/f"v2wicker{i}"/a
    exam,repeat=[read(d/(v+".json"))for v in ("exam","replay")]
    z=exam["proof"]
    baseline=read(old/"exam.json")["proof"]
    assert z==repeat["proof"] and z["seed"]==i and z["arm"]==a
    assert baseline==read(old/"replay.json")["proof"]and baseline["model"]==z["model"]
    assert z["exam"]==digest(old/"exam.json")and z["source"]==digest(HERE/"willow_run.py")
    assert len(z["cells"])==16
    key=dict(seed=i,arm=a)
    data["runs"].append(dict(**key,model=z["model"],basis=z["exam"],script=z["source"],exam=digest(d/"exam.json"),
                 again=digest(d/"replay.json"),seconds=exam["elapsed"],repeated=repeat["elapsed"]))
    for n in range(16):
        condition=z["cells"][str(n)]
        part=condition["rows"]
        assert len(part)==24
        for j in range(24):
            fields=part[str(j)]
            if n in (0,15):
                orig=baseline["records"]["common"if n==0 else "novel"][str(j)]["reads"]["ordinary"]
                assert orig["answer"]==fields["live"]["prediction"]and orig["fingerprint"]==fields["live"]["raw"]
            if a!="gru" and n==0:assert fields["key"]==fields["bank"]==fields["live"]
            for mode in t.MODES if a!="gru"else t.MODES[:1]:
                new=fields[mode]
                assert len(new["hit"])==4 and len(new["prediction"])==16
                data["proofs"].append(dict(**key,code=n,j=j,mode=mode,inputs=condition["deck"],logits=new["raw"],
                            choices=c.stamp(new["prediction"]),ties=new["ties"],proof=c.stamp(fields)))
                for d,(b,m,e)in enumerate(new["hit"]):
                    assert all(0<=k<=15 for k in (b,m,e))
                    good=bad=favours=0
                    if mode=="live"and a!="gru":
                        # Sum the two status-word gates in millionths, across four requests.
                        for x,u,y,v,total in fields["rates"][d*4:d*4+4]:
                            assert all(0<=p<=1 for p in (x,u,y,v)) and math.isfinite(total) and total>0
                            good+=round(u*1000000)
                            bad+=round(v*1000000)
                            favours+=int(u>v)
                    data["cases"].append(dict(**key,code=n,j=j,d=d,mode=mode,jobs=b,tools=m,signals=e,
                             good=good,bad=bad,favours=favours))
    t.summarise(data,i,a)


def emit():
    data=defaultdict(list)
    for i in (1,2,3):
        for a in c.ARMS:
            if (ROOT/f"v2willow{i}"/a/"replay.json").is_file():gather(data,i,a)
    for k,rows in data.items():
        for j in range(0,len(rows),1700):
            report.output("willow_%s_%02d.csv"%(k,j//1700+1),rows[j:j+1700])
    print("WILLOW",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
