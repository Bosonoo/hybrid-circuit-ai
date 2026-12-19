"""PLOT. Measure where exact story requirements occur in fixed VELLUM replies."""
from pathlib import Path
import re
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from vellum_cases import TOPICS
from vellum_scores import score


BANDS=((0,100),(100,300),(300,600),(600,900),(900,1200),(1200,None))


def positions(text,topic):
    words=[w.removesuffix("'s") for w in re.findall(r"\b[\w'-]+\b",text.lower())]
    out={}
    for k,word in zip(("name","role","problem","item","place"),topic,strict=True):
        places=[j for j,w in enumerate(words,1) if w==word.casefold()]
        out[k]=places
    return len(words),out


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def band(run,seed,j,key,size,where,eligible):
    for lo,hi in BANDS:
        visited=size>lo
        scope={k:sum(lo<p<=(hi or size) for p in v) for k,v in where.items()}
        yield dict(run=run,seed=seed,index=j,request=key,begin=lo+1,end=hi or "",
                   reached=visited,words=max(0,min(hi or size,size)-lo),
                   eligible=eligible,**scope,both=bool(scope["name"] and scope["item"]))


def summarize(run,seed,details):
    out=dict(run=run,seed=seed,n=len(details),longer=sum(r["longer"] for r in details),
             same32=sum(r["common"]>=32 for r in details),median_prefix=median(r["common"] for r in details),
             maximum_prefix=max(r["common"] for r in details))
    good=[d for d in details if d["eligible"]]
    return dict(**out,eligible=len(good),**{k:sum(d[k] for d in good) for k in
         ("named","item","both","later_name","later_item","later_both","follow","combined")})


def evaluate(run,doc,meta,codec):
    rows,totals=score(run,doc,meta,codec)
    seed=totals["seed"]
    measured={(d["index"],d["request"]):d for d in rows}
    details=[]
    bands=[]
    for j,topic in enumerate(TOPICS):
        long,short,question=[measured[j,k] for k in ("long","short","follow")]
        ok=long["ended"] and long["n"]>=1200 and long["distinct"]>=.90
        recall=long["ended"] and question["ended"] and question["correct_name"]
        a,b=[doc["results"][k][j]["text"] for k in ("long","short")]
        for text,k in ((b,"short"),(a,"long")):
            size,where=positions(codec.decode([z-8 for z in text]),topic)
            assert size==measured[j,k]["n"] and bool(where["name"])==measured[j,k]["person"]
            assert bool(where["item"])==measured[j,k]["item"]
            bands.extend(band(run,seed,j,k,size,where,ok))
        def first(k):
            return min(where[k],default=0)
        def last(k):
            return max(where[k],default=0)
        late=last("name")>900 and last("item")>900
        details.append(dict(run=run,seed=seed,index=j,long=long["n"],short=short["n"],
                 longer=long["n"]>short["n"],common=common(a,b),eligible=ok,
                 named=bool(where["name"]),item=bool(where["item"]),both=bool(where["name"] and where["item"]),
                 name_first=first("name"),name_last=last("name"),item_first=first("item"),item_last=last("item"),
                 later_name=last("name")>900,later_item=last("item")>900,later_both=late,
                 follow=recall,combined=recall and late))
    row=summarize(run,seed,details)
    assert row["eligible"]==totals["long"]
    return row,details,bands


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows,details,bands=[],[],[]
    for p in sorted(report.DATA.glob("v2workspace*/vellum_*.json")):
        run=p.stem.removeprefix("vellum_")
        assert re.fullmatch("[a-z]+(?:base|wide|large)[123]",run)
        d,m=[report.read(f.relative_to(report.DATA)) for f in (p,p.with_name(run+".json"))]
        row,part,items=evaluate(run,d,m,codec)
        rows.append(row)
        details.extend(part)
        bands.extend(items)
    if rows:
        assert len({r["run"] for r in rows})==len(rows)
        for dest,series in (("plot",rows),("plot_topics",details),("plot_bands",bands)):
            report.output("books_"+dest+".csv",series)
        print(len(rows),"runs",len(details),"pairs",sum(r["eligible"] for r in rows),
              "eligible",sum(r["combined"] for r in rows),"literal returns plus follow-up")


if __name__=="__main__":
    emit()
