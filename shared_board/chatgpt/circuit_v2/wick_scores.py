"""WICK offline controls. Private access limited to matching generated drafts and own training packs."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from wick import trials,summary,practice,digest
from concordance_scores import take,validate
from scriptorium_cases import PANEL,COURSES,cases,named,audit,signature


def assess(p,rates,units,read):
    tag,sub,_=validate(p,read)
    assert tag["course"] in COURSES and tag["restart"]
    tag["receipt"]=digest(p/"restart.json")
    rows=[]
    for panel in PANEL:
        tasks=cases(panel)
        parts=sub[panel]
        labels,_=audit(panel,parts)
        for x in labels:
            j,d=x["j"],x["draw"]
            task=tasks[j]
            b=parts[d][j]
            name=named(panel,task,b)
            details=trials(b["story"],rates,units,name,task["item"],task["job"])
            assert details["own_all"]==x["name_count"] and details["own_all"]+details["other_all"]==x["words"]
            assert bool(details["item_all"])==bool(x["item"]) and bool(details["job_all"])==bool(x["job"])
            level="held" if panel in ("return","single") else "earlier"
            values={key:x[key] for key in ("words","pieces","long","stopped","long_done","over","valid","screen","proof")}
            rows.append(dict(**tag,block=level,panel=panel,j=j,draw=d,**values,**details))
    assert len(rows)==96
    return tag,rows


def groups(tag,rows):
    for block in ("earlier","held"):
        g=[x for x in rows if x["block"]==block]
        assert len(g)==48
        kind={"all":g,"short":[x for x in g if not x["long"]],
              "no_stop":[x for x in g if x["long"] and not x["stopped"]],
              "no_name":[x for x in g if x["long_done"] and not x["valid"]],
              "within":[x for x in g if x["long_done"] and x["valid"] and not x["over"]],
              "excess":[x for x in g if x["long_done"] and x["over"]]}
        assert sum(map(len,kind.values()))==96
        for k,items in kind.items():
            yield dict(**tag,block=block,group=k,**summary(items))


def evidence(h,read):
    t=defaultdict(list)
    for i in (1,2,3):
        paths=[p for p in sorted(h.glob("v2scriptoriumroll*"+str(i)))
               if (p/"restart.json").is_file() and any("roll"+e+k in p.name
               for k in COURSES for e in ("graph","cpu","eager"))]
        if not paths:
            continue
        rates,units,meta=practice(h,i,read)
        t["reference"].append(meta)
        for p in paths:
            tag,rows=assess(p,rates,units,read)
            t["items"].extend(rows)
            t["counts"].extend(groups(tag,rows))
    return t


def emit():
    t=evidence(report.DATA,take)
    for name,rows in t.items():
        for k in range(0,len(rows),550):
            report.output("wick_"+name+"_%02d.csv"%(1+k//550),rows[k:k+550])
    print("WICK",len(t["items"]),len(t["counts"]))


if __name__=="__main__":
    emit()
