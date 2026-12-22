"""TURNPHRASE. Recount each decision from the archived answer indicators."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnphrase_run as run
from turnphrase_run import task,digest
import report


def inspect(data,h,i,k,get):
    p=run.folder(h,i,k)
    if not (p/"settings.json").exists():
        return
    c=get(p/"settings.json")
    assert c==dict(run.config(h,i,k,get),torch=c["torch"])
    again=(p/"restart.json").is_file()
    tag=dict(kind=k,seed=i,replayed=int(again),setup=digest(p/"settings.json"))
    data["settings"].append(dict(**tag,lock=c["lock"],salt=c["salt"],parent=c["prior"]))
    if not (p/"result.json").is_file():
        return
    obj=get(p/"result.json")
    proof=run.verify(p,obj)
    if again:
        assert get(p/"restart.json")==proof
    data["summary"].extend(dict(**tag,**z) for z in obj["totals"])
    data["test"].append(dict(**tag,useful=obj["useful"],both=obj["both"],result=proof["file"]))
    for panel in task.DECKS:
        for arm in task.CONDITIONS:
            z=obj["events"][panel][arm]
            for k,v in sorted(z["mask"].items()):
                data["outcomes"].append(dict(**tag,deck=panel,arm=arm,prior=z["state"],purpose=k,packed=v))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for k in task.case.ACTORS:
            inspect(data,h,i,k,lambda path:report.read(path.relative_to(h)))
    for k,rows in data.items():
        for j in range(0,len(rows),1200):
            file="turnphrase_"+k+"_%02d.csv"%(j//1200+1)
            report.output(file,rows[j:j+1200])
            assert (report.HERE/"metrics"/file).stat().st_size<910000
    print("TURNPHRASE",len(data["settings"]),len(data["summary"]),len(data["test"]))


if __name__=="__main__":
    emit()
