"""Compositional reuse audit. Count only, never export generated text."""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_pages import OPEN,END,FIND,PLACES
from scrap_cases import cases,screen
from scrap_scores import extract
import report


def study(text,card):
    args=dict(n=card["name"],c=card["colour"],o=card["item"])
    beginnings={s.format(f=f,p=p,**args) for s in OPEN for f in FIND for p in PLACES}
    endings={s.format(**args) for s in END}
    one,sep,two=text.partition(". ")
    a=bool(sep) and one+"." in beginnings
    b=bool(sep) and two in endings
    frame=text.lower()
    for key,value in args.items():
        frame=re.sub(r"\b"+re.escape(value.lower())+r"\b","{"+key+"}",frame)
    return a,b,frame


def count(file):
    d=report.read(file)
    _,events=extract(file)
    writing=d["turns"]["write"]["rows"]
    by={(e["key"],e["index"]):e for e in events}
    counts=Counter()
    frames=Counter()
    ok=Counter()
    for i,(row,card) in enumerate(zip(writing,cases(),strict=True)):
        assert row["before"]==["",""]
        text=row["after"][1]
        a,b,key=study(text,card)
        counts.update(dict(opening=a,ending=b,pair=a and b,named=screen(text,card)["named"],
                           interrupt=by["interrupt",i]["correct"],nonempty=bool(text)))
        if text:
            frames[key]+=1
        if by["write",i]["correct"]:
            assert text and all(screen(text,card).values())
            ok[key]+=1
            counts["pair_correct"]+=a and b
    fields={}
    control=file.parent.with_name(file.parent.name.removesuffix("_own")+"_control")/"result.json"
    if (report.DATA/control).is_file():
        _,items=extract(control)
        fields={k+"_wrong":sum(e["wrong_trial"] for e in items if e["key"]==k)
                for k in ("wait","discuss","other")}
    return dict(run=d["source"],seed=d["seed"],n=len(writing),
                **{k:counts[k] for k in ("named","nonempty","opening","ending","pair",
                                          "pair_correct","interrupt")},
                distinct=len(frames),largest=max(frames.values(),default=0),
                correct=sum(ok.values()),distinct_correct=len(ok),
                largest_correct=max(ok.values(),default=0),**fields)


def emit():
    rows=[]
    for p in sorted(report.DATA.glob("v2scrap_*_own/result.json")):
        if re.fullmatch(r"v2scrap_(?:pagebase|mingle|scrapbook|dispatch|dispatchlink|silt|reed|slate|quartz|rebind|bindery)(?:base|wide)[1-3]_own",p.parent.name):
            rows.append(count(p.relative_to(report.DATA)))
    if rows:
        report.output("books_pagetext.csv",rows)


if __name__=="__main__":
    emit()
