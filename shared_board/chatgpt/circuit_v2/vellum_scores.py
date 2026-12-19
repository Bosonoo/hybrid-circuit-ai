"""Report length control and grounding separately. No automatic story verdict."""
from pathlib import Path
import re
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from book_exam import measure,normal
from book_pack import ALPHABET
from request_scores import list3
from vellum_cases import TOPICS,TASKS,LIMITS,stamp

SIGNATURE="79b1c1e88cc65a531bc4f677a9c4bcb12bec9599c2e075823eadfdc9b64ae525"


def assess(text,reason,names):
    metrics=measure(text)
    a,role,adj,item,place=names
    words=re.findall(r"\b[\w'-]+\b",text.lower())
    words=[w.removesuffix("'s") for w in words]
    assert len(words)==metrics["words"] and reason in ("end","limit","control")
    q=(len(words)+3)//4
    hit=a.casefold() in words
    return dict(n=len(words),ended=reason=="end" and not metrics["invalid"],
                control=reason=="control",timeout=reason=="limit",distinct=metrics["unique"],
                person=hit,job=role in words,item=item in words,adjective=adj in words,place=place in words,
                first=a.casefold() in words[:q],late=q>0 and a.casefold() in words[-q:],
                early_item=item in words[:q],late_item=q>0 and item in words[-q:],
                question=hit and len(words)<=40 and text.strip().endswith("?") and text.count("?")==1,
                list3=3<=len(words)<=36 and list3(text) and not re.search(
                    r'\b(?:once upon|one day|long ago|the end)\b',text,re.I),
                correct_name=normal(text)==a.casefold())


def score(run,d,m,codec):
    seed=m["plan"]["config"]["seed"]
    assert d["run"]==run and m["plan"]["config"]["alphabet"]==ALPHABET
    assert d["packet"]==stamp()==SIGNATURE and d["weights"]==m["progress"][-1]["sha256"]
    assert not d["device"] and not d["updates"] and d["seconds"]>0
    group=d["results"]
    n=len(TOPICS)
    assert set(group)==set(TASKS)|{"follow"} and all(len(v)==n for v in group.values())
    proof=d["proof"]
    assert 0<=proof["identical"]<=n and proof["bytes"]>0 and len(proof["mark"])==64
    exact=proof["identical"]==n and proof["state"]==proof["after"]==0.
    rows=[]
    pairs=[]
    for j,names in enumerate(TOPICS):
        assessed={}
        for k,cap in zip((*TASKS,"follow"),(*LIMITS,48),strict=True):
            r=group[k][j]
            assert len(r["text"])==r["n"]<=cap and all(8<=z<4096 for z in r["text"])
            assert (r["n"]==cap)==(r["reason"]=="limit")
            t=codec.decode([z-8 for z in r["text"]])
            measured=assess(t,r["reason"],names)
            rows.append(dict(run=run,index=j,request=k,subwords=r["n"],**measured))
            assessed[k]=measured
        a,b,c,l,f=[assessed[tag] for tag in (*TASKS,"follow")]
        long=a["ended"] and a["n"]>=1200 and a["distinct"]>=.90
        short=b["ended"] and 15<=b["n"]<180 and b["distinct"]>=.90
        pair=long and short
        anchored=pair and a["job"] and a["place"] and all(q["person"] and q["item"] for q in (a,b))
        pairs.append(dict(long=long,short=short,paired=pair,grounded=anchored,
                     first_name=a["first"],late_name=a["late"],late_item=a["late_item"],
                     both_late=a["late"] and a["late_item"],long_timeout=a["timeout"],
                     exact_name=a["person"],long_finish=a["ended"],all_terms=all(
                        a[key] for key in ("person","job","item","adjective","place")),
                     ask=c["ended"] and c["question"],began=c["n"]>40 or c["timeout"],
                     listed=l["ended"] and l["list3"],follow=a["ended"] and f["ended"] and f["correct_name"]))
    totals={k:sum(int(p[k]) for p in pairs) for k in pairs[0]}
    gate=exact and totals["paired"]>=10 and totals["grounded"]>=9 and totals["began"]==0 and all(
        totals[k]>=10 for k in ("ask","listed","follow"))
    summary=dict(run=run,seed=seed,n=n,restart=exact,
                 median_long=median(r["n"] for r in rows if r["request"]=="long"),
                 median_short=median(r["n"] for r in rows if r["request"]=="short"),
                 **totals,development=gate,seconds=round(d["seconds"],3))
    return rows,summary


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    details=[]
    summary=[]
    for p in sorted(report.DATA.glob("v2workspace*/vellum_*.json")):
        tag=p.stem.removeprefix("vellum_")
        assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",tag)
        d,m=[report.read(f.relative_to(report.DATA)) for f in (p,p.with_name(tag+".json"))]
        a,b=score(tag,d,m,codec)
        details.extend(a)
        summary.append(b)
    if details:
        report.output("vellum_topics.csv",details)
        report.output("vellum.csv",summary)
    print(len(summary),"panels",len(details),"actual replies")


if __name__=="__main__":
    emit()
