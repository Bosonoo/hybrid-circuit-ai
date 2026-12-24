"""ROLELENS. Rebuild the abbreviated receipts, never posting generated language."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import json
from rolelens_totals import CONDITIONS,KINDS,tally


def stamp(o):return sha256(json.dumps(o,sort_keys=True,allow_nan=False).encode()).hexdigest()


def get(p):return report.read(p),report.FILES[p.as_posix()]


def study(t,i):
    path=Path(f"v2rolelens{i}")
    if not (report.DATA/path/"replay.json").is_file():return
    a,one=get(path/"exam.json")
    b,two=get(path/"replay.json")
    proof=a["proof"]
    info=proof["config"]
    assert info["seed"]==i and proof==b["proof"]
    root=Path(f"v2writelink{i}")
    branch=root/"twice"
    orig,expect=get(branch/"exam.json")
    again,repeated=get(branch/"replay.json")
    old=orig["proof"]
    assert old==again["proof"] and old["arm"]=="twice" and old["seed"]==i
    assert expect==info["source"]and repeated==info["prior"]
    assert info["learned"]==old["trained"]==get(branch/"fit.json")[1]
    assert old["check"]==info["intake"]==get(root/"linked"/"check.json")[1]
    assert info["deck"]==old["deck"]and info["reader"]==old["bank"]and info["interface"]==old["head"]
    assert all(sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()==v for k,v in info["files"].items())
    t["runs"].append(dict(seed=i,exam=one,replay=two,origin=expect,check=repeated,reader=info["reader"],
          head=info["interface"],deck=info["deck"],scripts=stamp(info["files"]),
          proof=stamp(proof),seconds=a["seconds"],again=b["seconds"]))
    for form,record in sorted(proof["study"].items()):
        for d,receipt in enumerate(record["proofs"]):
            key=form+"_"+str(d)
            data,ref=get(branch/(key+".json"))
            assert old["panels"][key]==receipt["file"]==ref
            assert receipt["drive"]==data["story_post"]["drive"]==receipt["nodes"]["pulse"]
            t["panels_seen"].append(dict(seed=i,form=form,d=d,receipt=ref,**receipt["nodes"]))
        for s,entry in record["read"].items():
            cfg=entry["settings"]
            assert cfg["n"]==1024 and math.isfinite(cfg["strength"])and cfg["strength"]>0
            assert cfg["d"]=={"first":1048,"pair":2096,"mixture":524,"pulse":192}[s]
            t["fits"].append(dict(seed=i,form=form,site=s,course=record["course"],
                  **{k:v for k,v in cfg.items()if k!="correct"},
                  **{k+mode:v for mode,hit in zip(("_same","_blind"),cfg["correct"],strict=True)
                     for k,v in zip(KINDS,hit,strict=True)}))
        for j,z in enumerate(record["entries"]):
            assert j%12==z["j"]%12 and j//12==z["d"]and z["form"]==form
            key=dict(seed=i,form=form,j=z["j"],d=z["d"])
            t["drafts"].append(dict(**key,before=z["old"],after=z["last"],story=z["story"],tool=z["tool"],
                 signal=z["signal"],draft=z["draft"],changed=z.get("changed",-1),first=z.get("first",-1),
                 donor=z.get("follows",-1),original=z.get("stayed",-1),shift=z.get("shift",-1),
                 **{k+name:v for name,which in (("_id","answer"),("_rival","other"))
                     for k,v in zip(KINDS,z[which],strict=True)}))
            for s,arm in CONDITIONS:
                a0=z["probe"]if s=="direct"else record["read"][s][arm][j]
                t["reads"].append(dict(**key,site=s,mode=arm,
                    **{k+name:v for name,which in (("","first"),("_gap","margin"),("_rank","rank"))
                       for k,v in zip(KINDS,a0[which],strict=True)}))
    tally(t,i)


def results(seeds=(1,2,3)):
    t=defaultdict(list)
    for i in seeds:study(t,i)
    return t


def emit():
    for key,rows in results().items():
        for j in range(0,len(rows),1200):
            report.output(f"rolelens_{key}_{1+j//1200:02d}.csv",rows[j:j+1200])
        print("ROLELENS",key,len(rows))


if __name__=="__main__":emit()
