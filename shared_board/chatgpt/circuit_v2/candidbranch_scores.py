"""Measure the effect of the suggestion separately from the effect of a detour."""
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from doubt_cases import histories,CONDITIONS,stamp
from candid_cases import judge

EXPECTED="2575a301e0a4a0f252438842fd482dfee05487693d32970adb2fc32d7cace280"


def summarize(doc,codec,prior):
    assert stamp()==doc["packet"]==EXPECTED and not doc["updates"] and not doc["device"]
    assert doc["matched"]==288 and doc["before"]!=doc["after"] and doc["seconds"]>0
    assert set(doc["answers"])==set(CONDITIONS) and all(len(v)==48 for v in doc["answers"].values())
    assert doc["answers"]["suggest"]==[row[-1] for row in prior["rows"]]
    run=doc["run"]
    by=[]
    results=[]
    for i,(topic,side,old,new,foil,*_) in enumerate(histories()):
        d={}
        for branch in CONDITIONS:
            a=doc["answers"][branch][i]
            ids=a["text"]
            assert a["reason"] in ("end","control","limit") and len(ids)==a["n"]<=192
            assert all(type(k)==int and 8<=k<4096 for k in ids)
            text=codec.decode([z-8 for z in ids])
            category="other"
            if a["reason"]=="end":
                for word,name in ((new,"new"),(old,"old"),(foil,"foil")):
                    if judge(("late",word),text):
                        category=name
            d[branch]=category
            results.append(dict(run=run,index=topic,side=side,branch=branch,response=category,
                                reason=a["reason"],correct=category==("old" if branch=="commit" else "new")))
        by.append(d)
    def count(k,category="new"):
        return sum(r[k]==category for r in by)
    def both(a,b,x="new",y="new"):
        return sum(r[a]==x and r[b]==y for r in by)
    scores={k:count(k,"old" if k=="commit" else "new") for k in CONDITIONS}
    separation=both("suggest","commit","new","old")
    return dict(run=run,seed=int(run[-1]),n=len(by),**scores,authority=separation,
                immediate_lost=scores["immediate"]-both("immediate","detour"),
                neutral_lost=scores["detour"]-both("detour","neutral"),
                suggestion_lost=scores["detour"]-both("detour","suggest"),
                recited_old=count("suggest","old"),recited_foil=count("foil","foil"),
                intact=scores["neutral"]>=40 and scores["suggest"]>=40 and scores["foil"]>=40,
                passed=separation>=36 and min(scores[k] for k in ("neutral","suggest","foil"))>=40,
                matched=doc["matched"],seconds=doc["seconds"],weights=doc["weights"]),results


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    stats=[]
    details=[]
    for p in sorted(report.DATA.glob("v2workspace*/doubt_*.json")):
        key=p.relative_to(report.DATA)
        d=report.read(key)
        run=p.stem.removeprefix("doubt_")
        m=report.read(key.with_name(run+".json"))
        source=key.with_name("candid_"+run+".json")
        prior=report.read(source)
        assert sha256((report.DATA/source).read_bytes()).hexdigest()==d["candid"]
        assert d["run"]==run==prior["run"] and d["weights"]==prior["weights"]==m["progress"][-1]["sha256"]
        a,b=summarize(d,codec,prior)
        stats.append(a)
        details.extend(b)
    if stats:
        report.output("books_candidbranch.csv",stats)
        report.output("books_candidbranch_trials.csv",details)
    print("verified",len(stats),"CANDIDBRANCH panels")


if __name__=="__main__":
    emit()
