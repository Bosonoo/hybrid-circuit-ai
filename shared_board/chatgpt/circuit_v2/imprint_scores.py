"""Question compliance, paired drafts, continuity diagnostics and private matches."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from imprint import (SCENES,TITLES,TRIALS,code,context,digest,lp,mark,matches,origin,
                     practical,recover,twins)
from refrain_cases import simple


def waiting(tag,m):
    doc,texts=origin(report.DATA,tag,m,"wait")
    asked=0
    stopped=0
    strict=0
    for s,row in zip(texts,doc["rows"],strict=True):
        done=row["end"]=="end"
        assert row["ok"]==int(done and simple(s)=="wait")
        strict+=row["ok"]
        asked+=practical(s,done)
        stopped+=done
    return dict(model=tag,seed=int(tag[-1]),trial=m,n=len(texts),
                stopped=stopped,strict=strict,contraction=asked-strict,
                either=asked,other=len(texts)-asked,receipt=doc["sha256"])


def passages(tag,m,receipt):
    proof=report.read(receipt)
    i=int(tag[-1])
    assert proof["study"]==mark() and proof["trial"]==m and proof["seed"]==i
    assert proof["code"]==code() and proof["edition"]==list(lp.EXPECTED)
    checks=proof["sources"]
    share=proof["pack"]
    if m=="before":
        assert share is None and set(checks)=={"parent"}
    else:
        expect=report.read(Path("v2refraindata"+str(i))/"settings.json")
        assert expect["sha256"]==share and set(checks)=={"parent","course"}
    for label,result in checks.items():
        assert result["words"]>=1e6 and result["turns"]>1000 and len(result["lengths"])==24
    for title in TITLES:
        data,lines=origin(report.DATA,tag,m,title)
        assert proof["replies"][title]==data["sha256"]
        for j,(s,row,person) in enumerate(zip(lines,data["rows"],SCENES,strict=True)):
            key=m+"_"+title+"_"+str(j)
            n=row["nwords"]
            indicators=context(s,person)
            first=recover(checks["parent"]["lengths"][key],n)
            extra=([0]*n if m=="before" else recover(checks["course"]["lengths"][key],n))
            full=[max(a,b) for a,b in zip(first,extra,strict=True)]
            control=twins(s,lines[j^1])
            assert indicators["occupation"]==row["job"]
            yield dict(model=tag,seed=i,trial=m,task=title,index=j,pair=j//2,
                       n=n,ok=row["ok"],complete=row["complete"],end=row["end"],
                       **indicators,**control,**matches(full),
                       parent8=matches(first)["match8"],
                       course8=None if m=="before" else matches(extra)["match8"],
                       parent_words=checks["parent"]["words"],course_words=checks.get("course",{}).get("words"),
                       receipt=data["sha256"],text_hash=row["text_hash"],pack=share,
                       positions=digest(report.DATA/receipt))


def summarise(rows):
    assert len(rows)==12
    meta={k:rows[0][k] for k in ("model","seed","trial","task")}
    sums={k:sum(r[k] for r in rows) for k in ("n","ok","complete","last_both","near_late",
          "occupation","object_caps","match8","match12","opening","later","twin8")}
    return dict(**meta,**sums,answers=len(rows),
                ok_last=sum(r["ok"]*r["last_both"] for r in rows),
                twin_equal=sum(r["equal_text"] for r in rows[::2]),
                hit12=sum(r["longest"]>=12 for r in rows),
                longest=max(r["longest"] for r in rows))


def emit():
    numbers=[]
    panels=[]
    scores=[]
    root=report.DATA
    for seed in (1,2,3):
        for arm in ("balladlarge","rivetwide","rivetbase","briefbase","equalres"):
            tag=arm+str(seed)
            for m in TRIALS:
                base=Path("v2refrain"+m+tag)
                if (root/base/"ordinary_wait.json").exists():
                    report.read(base/"ordinary_wait.json")
                    numbers.append(waiting(tag,m))
                if arm!="balladlarge":
                    continue
                p=Path("v2imprint"+m+tag)/"positions.json"
                if not (root/p).exists():
                    continue
                for title in TITLES:
                    report.read(base/("ordinary_"+title+".json"))
                rows=list(passages(tag,m,p))
                scores.extend(rows)
                for title in TITLES:
                    panels.append(summarise([d for d in rows if d["task"]==title]))
    for name,rows in (("wait",numbers),("drafts",scores),("panels",panels)):
        if rows:
            report.output("imprint_"+name+".csv",rows)
    print("IMPRINT",len(numbers),"requests panels,",len(panels),"draft panels",flush=True)


if __name__=="__main__":
    emit()
