"""TRIPWIRE public tables from the private diagnostics without revealing written content."""
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tripwire as m
import report


def evidence(h,read):
    t=defaultdict(list)
    p=m.folder(h)
    config=read(p/"settings.json")
    assert config==m.setup(h)
    stamp=dict(configuration=m.digest(p/"settings.json"),
       trial=m.signature([m.digest(p/(a+str(i)+"_score.json")) for i in (1,2,3) for a in m.PARENTS]))
    assert read(p/"checked.json")==stamp
    t["design"].append(dict(**{k:v for k,v in config.items() if k not in ("conditions","phase","code")},
            **{"code_"+k:v for k,v in config["code"].items()},
            conditions=m.signature(config["conditions"]),phase=m.signature(config["phase"]),**stamp))
    tok=m.Tokenizer.from_file(str(h/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in m.PARENTS:
            tag=dict(actor=a,seed=i)
            gate,doc,old=m.report(h,a,i,tok,read)
            assert read(p/(a+str(i)+"_score.json"))==gate
            t["results"].append(gate)
            for z in old["practice"]+doc["sources"]:
                t["inputs"].append(dict(**tag,**z))
            for k,x in old["weights"].items():
                t["fits"].append(dict(**tag,kind=k,count=len(x),weight=m.signature(x),
                   norm=sum(y*y for y in x)**.5,gain=x[-2] if k!="original" else None,
                   bias=x[-1],**{c:old[c] for c in ("prior","scale","targets","n","gains","harm")}))
            for key in ("trials","summary"):
                t[key].extend(dict(**tag,**row) for row in doc[key])
    return t


def emit():
    torch.set_num_threads(1)
    t=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for name,rows in t.items():
        size=720 if name=="trials" else 1300
        for j in range(0,len(rows),size):
            report.output("tripwire_"+name+"_%02d.csv"%(1+j//size),rows[j:j+size])
    print("TRIPWIRE",len(t["fits"]),len(t["results"]),len(t["trials"]),len(t["summary"]))


if __name__=="__main__":
    emit()
