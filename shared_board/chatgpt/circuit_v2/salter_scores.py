"""Verify paired replays, earlier complete results and ablations."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import salter_totals as t
from wickerr_cases import stamp,sha

ROOT=report.DATA.resolve()
HERE=Path(__file__).resolve().parent


def get(p):return report.read(p.relative_to(ROOT))
def digest(p):return sha(p.read_bytes())


def add(data,i,course,arm):
    tag=course+"_"+arm
    source=ROOT/f"v2wickerr{i}"/tag
    path=ROOT/f"v2salter{i}"/tag
    if not (path/"replay.json").exists():return
    a=get(path/"exam.json")
    b=get(path/"replay.json")
    proof=a["proof"]
    assert proof==b["proof"] and (proof["seed"],proof["course"],proof["arm"])==(i,course,arm)
    assert proof["code"]=={n:digest(HERE/(n+".py"))for n in ("willow_run","salter_run")}
    assert proof["identity"]==digest(source/"replay.json")
    origin=get(source/"replay.json")["proof"]
    assert proof["author"]==origin["model"]
    key=dict(seed=i,course=course,arm=arm)
    receipts=[]
    def record(p,m,j,z,deck):
        assert len(z["hit"])==4 and all(len(x)==3 for x in z["hit"])
        mask="m"+"".join(format(q,"x")for x in z["hit"]for q in x)
        assert len(mask)==13
        receipts.append(dict(**key,panel=p,mode=m,j=j,hit=mask,ties=z["ties"],deck=deck,
             raw=z["raw"],predicted=z["predicted"],proof=stamp(z)))
    assert set(proof["messages"])==set(t.TESTS)
    for p in t.TESTS:
        bundle=proof["messages"][p]
        assert bundle["source"]==origin["held"][p]["deck"]
        rows=bundle["rows"]
        for j in range(24):
            z=rows[str(j)]
            past=origin["records"][p][str(j)]["reads"]["ordinary"]
            assert z["full"]["raw"]==past["fingerprint"] and z["full"]["predicted"]==stamp(past["answer"])
            for mode,item in sorted(z.items()):
                record(p,mode,j,item,bundle["source"]if mode=="full"else bundle["prefix"])
    for q in range(16):
        row=proof["forms"][str(q)]
        for j in range(24):record("mask"+str(q),"full",j,row["rows"][str(j)],row["deck"])
    data["receipts"].extend(receipts)
    t.summary(data,key,receipts)
    data["runs"].append(dict(**key,author=proof["author"],reference=proof["identity"],code=stamp(proof["code"]),
         unique=len(receipts),exam=digest(path/"exam.json"),replay=digest(path/"replay.json"),
         seconds=a["seconds"],reverse=b["seconds"]))


def emit():
    data=defaultdict(list)
    for i in (1,2,3):
        for course in t.COURSE:
            for arm in t.ARMS:add(data,i,course,arm)
    for k,rows in data.items():
        for j in range(0,len(rows),1800):report.output("salter_%s_%02d.csv"%(k,j//1800+1),rows[j:j+1800])
    print("SALTER",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
