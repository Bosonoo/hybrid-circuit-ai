"""CONCOURSE. Compare both passes of every private synthetic visit before scoring."""
from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from concourse_run import folder,read,pin,sha,code,DECK,base
from concourse_cases import SETS,FRESH,check,cases
from streetcar_grade import judge
from reed_run import fingerprint_arrays
from switchplate_live_report import output
from loom_counts import rows
import concourse_counts as public


def digest(h,i):
    d=folder(h,i)
    src=base.folder(h,i)
    rec=read(src/"sealed.json")
    assert rec["profile"]["code"]==base.pack.code()and rec["sha"]==sha(src/"desk.pt")
    z=read(d/"check.json")
    assert z["seed"]==i and z["package"]==rec["sha"]and z["code"]==code()
    assert z["count"]==rec["profile"]["count"]and check(i)==DECK==z["cases"]
    assert z["parent"]==rec["profile"]["model"]and z["source"]==rec["profile"]["source"]
    header=dict(seed=i,pack=rec["sha"],source=z["source"],count=z["count"],model=z["model"],
         original=z["parent"],deck=DECK,visible=z["lens_words"],correct=z["lens_correct"],
         live=44965,isolation=z["isolation"],check=sha(d/"check.json"),scripts=pin(code()),atlas=z["ref"])
    return d,z,header


def group(bag,panel,paired=True):
    d,stamp,m=bag
    i=m["seed"]
    tag=dict(seed=i,panel=panel)
    tasks=cases(i,panel)
    detail=[];clock=[]
    saved=d/(panel+"_restart.npz")
    assert saved==saved.resolve()
    restored="none"
    if saved.is_file():
        with np.load(saved,allow_pickle=False)as u:
            restored=fingerprint_arrays({k:u[k]for k in u.files})
    for j,task in enumerate(tasks):
        a,b=[d/f"{panel}_{key}{j}.json"for key in ("exam","repeat")]
        if not paired and not a.is_file():continue
        x=read(a)
        p=x["proof"]
        assert x["digest"]==pin(p)and p["identity"]==stamp and p["index"]==j and p["panel"]==panel
        assert p["task"]==pin(task)and len(p["control"])==len(task["turns"])
        assert 1<=len(p["turns"])<=len(p["control"])
        if paired:
            y=read(b)
            assert p==y["proof"]and x["digest"]==y["digest"]
            clock.append(dict(**tag,j=j,first=sha(a),repeat=sha(b),data=pin(p),
                             ms=round(1000*x["seconds"]),again=round(1000*y["seconds"])))
        for k,tx in enumerate(p["turns"]):
            dy=p["control"][k]
            v=judge("earlier"if panel in FRESH else panel,task,k,tx,dy)
            detail.append(dict(**tag,j=j,cue=pin(task["turns"][k][1]),utterance=pin(dy["text"]),
                         sent=pin(tx["send"]),before=dy["stamp"],**v))
    block=dict(**tag,model=m["pack"],schedule=pin(tasks),times=pin(clock),items=pin(detail),
               snapshot=sha(saved)if saved.is_file()else"none",restored=restored)
    return block,clock,detail


def report(h):
    table={k:[]for k in public.RAW}
    starts={r["seed"]for r in rows("models","streetcar")}
    for i in (1,2,3):
        if i not in starts:continue
        if not all((folder(h,i)/f"{panel}_{stage}{j}.json").exists()
          for panel in SETS for j in range(len(cases(i,panel)))for stage in ("exam","repeat")):continue
        bag=digest(h,i)
        table["models"].append(bag[-1])
        for panel in SETS:
            block,clock,detail=group(bag,panel)
            table["blocks"].append(block)
            table["times"].extend(clock)
            table["items"].extend(detail)
    table.update(public.total(**table))
    for key,data in table.items():
        for j in range(0,len(data),384):
            output(f"concourse_{key}_{j//384+1:03d}.csv",data[j:j+384])
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
