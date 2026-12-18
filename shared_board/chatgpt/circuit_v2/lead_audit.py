"""Look for impending same-frame displacement at archived ink onsets.

These are recorder examples. Successes are sampled, and errors are
oversampled. Nothing here is an estimate of the full policy's error rate.
"""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import checkpoint as ck
from trainer import now


def read(p):
    return json.loads(p.read_bytes())


def onsets(panel,task,prefix=None):
    result=[]
    for x in panel["examples"]:
        case=panel["rows"][x["id"]]
        ink=case["ink"]
        if not ink:
            continue
        pos=np.asarray(x["xy"],float)
        motion=np.linalg.norm(np.diff(pos,axis=0,prepend=pos[:1]),axis=1)
        offset=0 if task=="two" else prefix["replies"][case["layout"]]["stop"]
        for j,down in enumerate(ink["down"]):
            if task=="return" and j==0:
                continue
            t=down-offset if task=="return" else down
            if j>=5 or t<3 or t>=len(pos):
                continue
            mark=ink["strokes"][j]
            if task=="join" and j==0:
                stable=ink["reentry"]
            else:
                assert mark["down"]==t+offset
                stable=mark["stable"]
            onset=float(motion[t])
            before=float(motion[t-2:t].max())
            assert max(x["fingers"][t])>=.6499
            result.append(dict(example=x["id"],panel=panel["origin"],stroke=j+1,
                frame=t,stable=stable,now=onset,before=before,initial_level=max(x["fingers"][t]),
                contact1=onset>.30,contact2=before>.30,close_call=min(abs(onset-.30),abs(before-.30))<.0003))
    return result


def matrix(records):
    summary={"n":len(records),"unstable":sum(not r["stable"] for r in records)}
    for name,flag in (("past","contact2"),("next","contact1")):
        summary[name+"_caught"]=sum(not r["stable"] and r[flag] for r in records)
        summary[name+"_missed"]=sum(not r["stable"] and not r[flag] for r in records)
        summary[name+"_false"]=sum(r["stable"] and r[flag] for r in records)
    summary["rounding"]=sum(r["close_call"] for r in records)
    return summary


def audit(a):
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    info=dict(at=now(),sources=ck.source(),usd=0,os_input=False,diagnostic=True)
    ck.record(root/"settings.json",info)
    assembled=[]
    for i in (1,2,3):
        for name in ("maturebase","patientbase","steadybase","settlebase","witnessbase",
                     "mature","midmature","midrejoin","rejoin","lead","midlead"):
            for split in ([""] if name.endswith("base") else ["check","dev","fresh"]):
                task="two" if not split else "join" if name.startswith("mid") else "return"
                series=f"v2{name}{i}"+(split+task if split else "")
                folder=ck.private(series)
                if not (folder/"settings.json").is_file():
                    continue
                settings=read(folder/"settings.json")
                origins=settings["origins"]
                files=[folder/f"{task}_{o}.json" for o in origins]
                if not all(p.is_file() for p in files):
                    continue
                rows=[]
                for o,f in zip(origins,files,strict=True):
                    prior=None
                    if task!="two":
                        tag="cut" if task=="join" else "pause"
                        prior=read(ck.private(settings["previous"])/f"{tag}_{o}.json")
                    rows.extend(onsets(read(f),task,prior))
                grouped=matrix(rows)
                assembled.append(dict(run=series,task=task,split=split,seed=i,records=rows,summary=grouped))
                print(series,grouped,flush=True)
    assert assembled
    ck.record(root/"impending.json",dict(**info,items=assembled))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    audit(p.parse_args())
