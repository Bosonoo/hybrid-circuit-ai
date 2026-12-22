"""NEARLINER. Fixed row audit and outcome export without weights or words."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from nearliner_draft import study,frozen,cell,task,digest,folder,config


def read(h,p):
    return report.read(p.relative_to(h))


def inspect(t,h,i,k,load):
    p=study.folder(h,i,k)
    if not (p/"settings.json").is_file():
        return
    setup=load(p/"settings.json")
    expected=study.config(h,i,k,load)
    assert setup["torch"].split("+")[0]==expected["torch"].split("+")[0]
    assert setup==dict(expected,torch=setup["torch"])
    again=(p/"restart.json").is_file()
    tag=dict(seed=i,actor=k,restored=int(again))
    t["settings"].append(dict(**tag,setup=digest(p/"settings.json"),lock=setup["lock"],
            step=setup["updates"],batch=setup["batch"],sample=setup["sample"],pool=setup["pool"],
            rate=setup["learn"],clip=setup["norm"],source=setup["parent"],base=setup["model"],
            file=setup["code"]["nearliner_run"]))
    if not (p/"fit.json").is_file():
        return
    learned=load(p/"fit.json")
    assert learned["source"]==digest(p/"settings.json")
    for a in cell.FIT:
        row=learned["heads"][a]
        t["fit"].append(dict(**tag,method=a,added=len(row["contact"]),epochs=learned["samples"]/learned["pages"],
              exposures=learned["samples"],seen=learned["exposure"],sham_same=learned["shuffle_matches"],
              seconds=row["seconds"],total=learned["seconds"],proof=digest(p/"fit.json")))
        t["training"].extend(dict(**tag,method=a,**s) for s in row["curve"])
    if not (p/"result.json").is_file():
        return
    obs=load(p/"result.json")
    stamp=study.verify(p,learned,obs)
    if again:
        assert stamp==load(p/"restart.json")
    for row in obs["rows"]:
        y=study.np.unpackbits(study.np.frombuffer(bytes.fromhex(row["hits"]),study.np.uint8))
        assert len(y)==row["n"] and y.sum()==row["correct"]
        if row["pair_test"]:
            assert y.reshape(-1,2).all(1).sum()==row["couples"]
        t["cases"].append(dict(**tag,**row,proof=stamp["result"]))
    t["summary"].extend(dict(**tag,**v) for v in obs["summary"])


def earlier(t,h,i,a,load):
    p=folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=load(p/"settings.json")
    ref=config(h,a,i,load)
    assert ref["torch"].split("+")[0]==cfg["torch"].split("+")[0]
    assert cfg==dict(ref,torch=cfg["torch"])
    if not (p/"result.json").is_file():
        return
    d=load(p/"result.json")
    assert d["setup"]==digest(p/"settings.json") and len(d["rows"])==32
    done=(p/"restart.json").exists()
    stamp=digest(p/"result.json")
    if done:
        assert load(p/"restart.json")==dict(result=stamp,records=32)
    t["drafts"].extend(dict(writer=a,seed=i,restored=int(done),model=cfg["model"],
            **r,setup=d["setup"],result=stamp) for r in d["rows"])


def emit():
    t=defaultdict(list)
    h=report.DATA
    for i in (1,2,3):
        for k in ("rich","grurich"):
            inspect(t,h,i,k,lambda p:read(h,p))
        for a in frozen.WRITERS:
            earlier(t,h,i,a,lambda p:read(h,p))
    for k,rows in t.items():
        for j in range(0,len(rows),1200):
            file="nearliner_"+k+"_%02d.csv"%(j//1200+1)
            report.output(file,rows[j:j+1200])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("NEARLINER",len(t["cases"]),len(t["drafts"]))


if __name__=="__main__":
    emit()
