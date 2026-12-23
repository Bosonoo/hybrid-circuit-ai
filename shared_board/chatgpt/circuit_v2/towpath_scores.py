"""Derive role confusions from saved TOWPATH predictions."""
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import towpath_run as trial
from towpath_run import c
from towline_scores import counts,report

def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def total(x,y,types):
    numbers=counts(x,y)
    for j,goal in enumerate(c.TASKS):
        wrong=x[:,:,j]!=y[:,:,j]
        first=x[:,:,j][wrong].tolist()
        for k,key in enumerate(("other","job","tool","signal")):
            numbers[goal+"_as_"+key]=sum(types.get(t,0)==k for t in first)
    return numbers


def emit():
    cases=trial.issued()
    h=report.DATA.resolve()
    get=lambda p:report.read(p.relative_to(h))
    sums=[]
    records=[]
    for i in (1,2,3):
        p=h/("v2towpath"+str(i))
        if not (p/"result.json").is_file():continue
        base=h/("v2towline"+str(i))
        cfg=get(p/"settings.json")
        assert cfg==dict(seed=i,cases=cases,parent=digest(base/"result.json"),
             source=digest(base/"settings.json"),code=digest(Path(trial.__file__)))
        entry=get(p/"result.json")
        assert digest(p/"settings.json")==entry["settings"] and set(entry["rows"])==set(c.ARMS)
        again=(p/"restart.json").is_file()
        if again:assert get(p/"restart.json")==dict(seal=digest(p/"result.json"))
        vocab=c.data(i)[0]["vocab"]
        types=trial.literal(vocab)
        for arm,raw in entry["rows"].items():
            assert raw["source"]==digest(base/(arm+".json"))
            assert set(raw["answers"])==set(trial.ARMS)
            for tag,v in raw["answers"].items():
                target=np.asarray([vocab.index(t)for _,t in trial.inputs(tag)]).reshape(24,4,3)
                x=np.asarray(v).reshape(24,4,3)
                assert (x>=0).all() and (x<len(vocab)).all()
                info=dict(seed=i,arm=arm,wording=tag)
                sums.append(dict(**info,replay=int(again),result=digest(p/"result.json"),
                                 settings=digest(p/"settings.json"),**total(x,target,types)))
                for j in range(24):
                    records.append(dict(**info,j=j,pattern="_".join(map(str,x[j].flatten().tolist()))))
    for name,rows in (("totals",sums),("patterns",records)):
        for j in range(0,len(rows),720):report.output(f"towpath_{name}_{j//720+1:02d}.csv",rows[j:j+720])
    print("TOWPATH",len(records),len(sums))


if __name__=="__main__":emit()
