"""FOLIOEDGE. Per crop and per condition, no paper body or personal data."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import folioedge_run as run
from folioedge_run import task,digest,np


def inspect(t,h,i,k,load):
    author=k in run.WRITERS
    p=run.old_folder(h,k,i) if author else run.folder(h,i,k)
    if not (p/"settings.json").is_file():
        return
    cfg=load(p/"settings.json")
    expected=run.condition(h,k,i,load) if author else run.config(h,i,k,load)
    assert expected["torch"].split("+")[0]==cfg["torch"].split("+")[0]
    assert cfg==dict(expected,torch=cfg["torch"])
    restore=(p/"restart.json").is_file()
    tag=dict(actor=k,seed=i,restored=int(restore))
    t["settings"].append(dict(**tag,source=digest(p/"settings.json"),seed_deck=task.BASE,lock=task.lock(),
           initial=cfg.get("source",cfg.get("weights")),prior=cfg.get("base",cfg.get("prior")),
           file=cfg["code"] if author else cfg["files"]["folioedge_run"]))
    if not (p/"result.json").is_file():
        return
    d=load(p/"result.json")
    assert d["config"]==digest(p/"settings.json")
    stamp=digest(p/"result.json")
    if restore:
        assert load(p/"restart.json")==dict(result=stamp,rows=len(d["rows"]))
    if author:
        originals=run.pages(h,k,i,load)
        assert len(d["rows"])==36
        for r in d["rows"]:
            assert originals[r["j"],r["draw"]][2:]==(r["valid"],r["tape"])
            t["drafts"].append(dict(**tag,**r,proof=stamp))
        return
    assert d["decision"]==run.decision(d["rows"])
    for v in d["rows"]:
        yes=np.unpackbits(np.frombuffer(bytes.fromhex(v["flags"]),np.uint8)).reshape(task.N*2,6)
        pos=np.frombuffer(bytes.fromhex(v["winners"]),np.uint8)
        assert np.array_equal(pos==v["displaced"]*2,yes[:,5])
        assert all(yes[:,j].sum()==v[name] for j,name in enumerate(
          ("correct","follows_rival","follows_first","fixed","majority","top")))
        assert v["both"]==yes[:,0].reshape(-1,2).all(1).sum()
        t["positions"].append(dict(**tag,**v,proof=stamp))
    for group,x in d["decision"].items():
        t["summary"].append(dict(**tag,group=group,**x))


def emit():
    t=defaultdict(list)
    home=report.DATA
    for i in (1,2,3):
        for k in ("rich","grurich",*run.WRITERS):
            inspect(t,home,i,k,lambda x:report.read(x.relative_to(home)))
    for name,rows in t.items():
        for j in range(0,len(rows),600):
            key="folioedge_"+name+"_%02d.csv"%(1+j//600)
            report.output(key,rows[j:j+600])
            assert (report.HERE/"metrics"/key).stat().st_size<930000
    print("FOLIOEDGE",len(t["positions"]),len(t["drafts"]))


if __name__=="__main__":
    emit()
