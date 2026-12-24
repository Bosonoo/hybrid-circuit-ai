"""Compare exact frozen field/drive receipts with the unassisted words if complete."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from roledrop_totals import roll,ROLES
import roledrop_run as run
from roledrop_run import w,c
from seafold_verify import decode
from tokenizers import Tokenizer
import torch


def get(f):
    value=report.read(f)
    return value,report.FILES[f.as_posix()]


def emitted(t,info,arm,entry,base,tok,mask):
    if not(report.DATA/arm/"replay.json").is_file():return {}
    exam,dig=get(arm/"exam.json")
    repeat,again=get(arm/"replay.json")
    proof=exam["proof"]
    assert proof==repeat["proof"]and proof["deck"]==entry["deck"]
    assert all(proof[k]==v for k,v in entry["author"].items())
    t["authors"].append(dict(**info,exam=dig,replay=again,bundle=proof["net"]))
    emitted={}
    for name,test in entry["items"].items():
        frame,code=get(arm/(name+".json"))
        assert proof["panels"][name]==code
        form,d=name.rsplit("_",1)
        for k,x in test["marks"].items():
            raw=frame[k+"_post"]
            assert all(raw[v]==x[v]for v in ("post","permission","field","drive"))
        for j,story in enumerate(decode(frame["story"],tok,mask,192)):
            case=run.panels.scene("far"if form=="far"else "common",j+12*int(form=="far"),int(d))
            result=run.panels.root.story(case,story)
            emitted[name,j]=dict(**{r:int(result[r])for r in ROLES},finger=w.stamp(story))
    assert len(emitted)==144
    return emitted


def sample(t,i):
    h=run.site(Path("."),i)
    if not(report.DATA/h/"replay.json").exists():return
    a,first=get(h/"exam.json")
    z,second=get(h/"replay.json")
    q=a["proof"]
    assert z["proof"]==q and q["files"]==run.scripts()and q["seed"]==i
    assert set(q["tests"])==set(c.ARMS)
    t["runs"].append(dict(seed=i,exam=first,replay=second,result=w.stamp(q),method=w.stamp(q["files"]),
                          seconds=a["seconds"],reverse=z["seconds"]))
    tok=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    mask=torch.tensor(get(Path(f"v2seafoldcourse{i}/queries.json"))[0]["legal"],dtype=torch.bool)
    base=Path(f"v2braid{i}")
    p,original=get(base/"linked/check.json")
    for arm in c.ARMS:
        entry=q["tests"][arm]
        proof=entry["author"]
        tag=dict(seed=i,arm=arm)
        rec,fit=get(base/arm/"fit.json")
        assert proof["seed"]==i and proof["arm"]==arm and proof["trained"]==fit
        assert proof["check"]==original and proof["head"]==rec["proof"]["trained"]
        assert proof["bank"]==p["proof"]["plan"]["stamp"]
        results=emitted(t,tag,base/arm,entry,base,tok,mask)
        t["fits"].append(dict(**tag,bundle=proof["net"],matching=int(bool(results)),
                         added=proof["added"],head=proof["head"],bank=proof["bank"],
                         fit=fit,deck=entry["deck"],previous=original))
        for name,trial in sorted(entry["items"].items()):
            g,d=name.rsplit("_",1)
            assert g in run.GROUPS
            for site,stamp in sorted(trial["marks"].items()):
                t["marks"].append(dict(**tag,form=g,d=int(d),stage=site,
                    **{k:v for k,v in stamp.items()if isinstance(v,str)}))
                for j in range(12):
                    t["activity"].append(dict(**tag,form=g,d=int(d),stage=site,j=j+12*int(g=="far"),
                        **{k:stamp[k][j]for k in ("permission","motion","delta")}))
            for test,v in sorted(trial["results"].items()):
                for j in range(12):
                    target=trial["target"][j]
                    rival=trial["rival"][j]
                    output=results.get((name,j),{})
                    for l,kind in enumerate(ROLES):
                        actual,word=v["elect"][j][l],v["word"][j][l]
                        want,other=target[l],rival[l]
                        assert want!=other and 0<=min(other,want)<=max(other,want)<131
                        certain=int(actual==want)
                        hit=output.get(kind,0)
                        ready=int(bool(output))
                        t["items"].append(dict(**tag,form=g,test=test,j=j+12*int(g=="far"),d=int(d),kind=kind,
                            want=want,rival=other,first=actual,word=word,correct=certain,no_blank=int(word==want),
                            paired=int(v["margin"][j][l]>1.e-8),empty=int(actual==131),other=int(actual==other),
                            rank=v["order"][j][l],prob=v["value"][j][l],margin=v["margin"][j][l],
                            abstain=v["none"][j][l],probe=v["stamp"],available=ready,spoken=hit,
                            used=certain*hit,ignored=ready*certain*(1-hit),rescued=(1-certain)*hit,
                            draft=output.get("finger","")))


def collect():
    t=defaultdict(list)
    for i in (1,2,3):sample(t,i)
    roll(t)
    return t


def emit():
    t=collect()
    for key,rows in t.items():
        for j in range(0,len(rows),750):report.output("roledrop_%s_%03d.csv"%(key,j//750+1),rows[j:j+750])
    print("ROLEDROP",len(t["runs"]),len(t["items"]),len(t["authors"]),len(t["change"]))


if __name__=="__main__":emit()
