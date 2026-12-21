"""Check physical source receipts and compare direct sentences after a forced view."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import reopen_finish
from reopen_run import (FAMILIES,COURSES,LOCK,parent,directory,signature,digest,files,load,
                      verified,deck,papers,assess,VIEWS,QUESTIONS)

ROOT=report.DATA


def fetch(p):
    return report.read(p.relative_to(ROOT))


def examine(x,row):
    marks=x["views"]
    answers=x["replies"]
    ready=row["typed"] and row["eligible"] and all(marks.get(k,{}).get("legible") for k in
                                                      ("own","altered"))
    def point(k,s):
        z=answers.get(k+"_"+s)
        return int(bool(z and z["success"] and marks[k]["legible"]))
    def effect(s):
        return int(bool(ready and point("own",s) and point("altered",s)))
    def changed(s):
        return int(bool(ready and answers["own_"+s]["answer"]!=answers["altered_"+s]["answer"]))
    src,read,line=map(effect,("owner","file","line"))
    older=point("absent","line")
    new=point("own","line")
    report0=dict(qualified=int(bool(ready)),owner=src,read=read,continuation=line,
         combined=int(bool(src and read and line)),name_shift=changed("file"),
         sentence_shift=changed("line"),ask_shift=changed("owner"),alone=older,actual=new,
         blank=point("blank","line"),changed=point("altered","line"),
         gained=int(new and not older),lost=int(older and not new),
         visible=point("own","file"),inferred=point("absent","file"),request=point("own","owner"),
         marker=int(bool(row["typed"] and marks.get("own",{}).get("legible"))))
    return report0


def summary(rows):
    assert len(rows)==4
    total={k:sum(r[k] for r in rows) for k in ("typed","qualified","marker","owner","read",
           "continuation","combined","ask_shift","name_shift","sentence_shift","alone","actual",
           "blank","changed","gained","lost","visible","inferred","request")}
    return dict(**total,passed=int(total["qualified"]>=3 and total["combined"]>=3 and
                total["gained"]>=1 and total["lost"]==0),predicted=int(total["combined"]<=1))


def one(t,f,i,c,cases):
    out=directory(ROOT,f,i,c)
    old=parent(ROOT,f,i,c)
    if not (out/"settings.json").exists():
        return
    cfg=fetch(out/"settings.json")
    assert cfg["receipt"]==LOCK and cfg["code"]==files()
    assert cfg["base"]==digest(old/"settings.json") and cfg["replay"]==digest(old/"result.json")
    tag=dict(family=f,seed=i,course=c)
    assert all(cfg[k]==v for k,v in tag.items())
    t["settings"].append({**{k:v for k,v in cfg.items() if k!="code"},**cfg["code"]})
    records=[]
    proofs={}
    for j,case in enumerate(cases):
        path=out/("case%d.json"%j)
        if not path.is_file():
            continue
        z=fetch(path)
        assert z["number"]==j and z["settings"]==signature(cfg) and z["private"]==digest(
              path.with_suffix(".private"))
        val=load(path.with_suffix(".private"))
        assert val.keys()==z["replies"].keys()
        prior,original=reopen_finish.checked(old,j)
        if "absent_editor" in z:
            assert not prior["typed"] and z["absent_editor"]==digest(Path(reopen_finish.__file__))
        assert z["prior"]==prior
        pages,expected=papers(case,original)
        assert all(z[k]==v for k,v in expected.items())
        view=dict(**tag,j=j)
        for mode,m in z["views"].items():
            assert mode in VIEWS and m["expected"]==len(pages.get(mode,""))
            t["pages"].append(dict(**view,view=mode,**m))
            if m["size"]<0:
                assert not m["legible"]
                continue
            for k,_,limit in QUESTIONS:
                key=mode+"_"+k
                r=z["replies"][key]
                assert 1<=r["draws"]<=limit
                result=assess(case,mode,k,val[key],r["ended"],original)
                assert all(r[key]==v for key,v in result.items())
                # Report punctuation separately without changing the preregistered grade.
                from reopen_cases import TWIN
                required=TWIN[j] if mode=="altered" and k=="file" else case["name"]
                mark=int(k!="line" and r["ended"] and val[key].strip()==required+".")
                t["answers"].append(dict(**view,view=mode,query=k,legible=m["legible"],
                                          terminal_period=mark,**r))
        assert bool(prior["typed"])==bool(z["replies"])
        values=dict(**prior,**expected)
        effect=examine(z,values)
        scored=dict(**view,**values,**effect,output=z["private"],seconds=z["seconds"],
                    absent_editor=z.get("absent_editor",""))
        t["visits"].append(scored)
        records.append(scored)
        proofs[str(j)]=digest(path)
    if (out/"result.json").exists():
        completed=fetch(out/"result.json")
        assert completed["config"]==signature(cfg) and completed["cases"]==proofs
        t["decisions"].append(dict(**tag,assigned=4,**summary(records),
                 result=digest(out/"result.json")))


def emit():
    t=defaultdict(list)
    cases,version=deck()
    assert version==LOCK
    for i in (1,2,3):
        for c in COURSES:
            for f in FAMILIES:
                one(t,f,i,c,cases)
    print("REOPEN",len(t["visits"]),len(t["answers"]),len(t["decisions"]))
    for k,rows in t.items():
        if rows:
            report.output("reopen_"+k+".csv",rows)


if __name__=="__main__":
    emit()
