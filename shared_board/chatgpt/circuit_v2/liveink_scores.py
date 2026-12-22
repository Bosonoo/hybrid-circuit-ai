"""LIVEINK. Verify exact pre-movement receipts. No private text or tensors in the report."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import liveink_run as run
import report


def inspect(data,h,a,i,load):
    p=run.folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    check=load(p/"settings.json")
    assert check==run.config(h,a,i,load)
    tag=dict(family=a,seed=i,restored=int((p/"restart.json").is_file()))
    setup=run.digest(p/"settings.json")
    data["settings"].append(dict(**tag,settings=setup,scripts=run.signature(check["code"]),
       history=check["permission"],eye=check["display"],reader=check["trained"],lock=check["course"],
       cap=check["window"],added=check["transient"],window=check["candidate"]))
    if not (p/"result.json").exists():
        return
    obj=load(p/"result.json")
    rows=obj["items"]
    assert obj==dict(config=setup,items=rows,**run.result(rows))
    proof=run.digest(p/"result.json")
    if tag["restored"]:
        assert load(p/"restart.json")==dict(result=proof,n=len(rows))
    for key in ("summary","histories","items"):
        data[key].extend(dict(**tag,**r) for r in obj[key])
    data["comparison"].append(dict(**tag,**obj["contrast"],result=proof))


def emit():
    h=report.DATA
    data=defaultdict(list)
    for a in run.task.c.ACTORS:
        for i in (1,2,3):
            inspect(data,h,a,i,lambda p:report.read(p.relative_to(h)))
    for k,rows in data.items():
        for j in range(0,len(rows),1400):
            file="liveink_"+k+"_%02d.csv"%(j//1400+1)
            report.output(file,rows[j:j+1400])
            assert (report.HERE/"metrics"/file).stat().st_size<940000
    print("LIVEINK",len(data["settings"]),len(data["items"]),len(data["comparison"]))


if __name__=="__main__":
    emit()
