"""Frozen two-sided object and protagonist evidence, separate from writing quality."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_exam import measure,normal
from prop_cases import stamp,cases,SCENES,LIMIT
from plot_scores import common
import report


FROZEN="6f7b67cde9973a207061886aa4af6430cc2fd346b39d5b7b41d78e8fc655dd5d"


def assess(scene,text,why,answer,reply_end):
    w=[s.removesuffix("'s") for s in re.findall(r"\b[\w'-]+\b",text.lower())]
    m=measure(text)
    assert m["words"]==len(w) and why in ("limit","control","end")
    proper=why=="end" and not m["invalid"]
    name=scene["person"].lower() in w
    item=scene["item"] in w
    other=scene["other"] in w
    later=scene["item"] in w[900:]
    follow=proper and reply_end=="end" and normal(answer)==scene["item"]
    valid=proper and item and name and not other
    length=proper and len(w)>=1200 and m["unique"]>=.90
    return dict(words=len(w),distinct=m["unique"],most=m["most"],ended=proper,
                length=length,name=name,item=item,rival=other,late=later,follow=follow,
                subject=valid,full=valid and later and length and follow)


def pairs(items):
    n=len(SCENES)
    assert len(items)==2*n
    by={(r["index"],r["side"]):r for r in items}
    return {k+"_pairs":sum(bool(by[i,0][k] and by[i,1][k]) for i in range(n))
            for k in ("length","name","item","subject","late","follow","full")}


def evaluate(run,doc,meta,codec):
    assert doc["packet"]==stamp()==FROZEN and doc["run"]==run
    assert doc["weights"]==meta["progress"][-1]["sha256"] and not doc["actuated"] and doc["updates"]==0
    c=meta["plan"]["config"]
    assert c["kind"]=="glint" and c.get("spine","glint")+"wide"+str(c["seed"])==run
    assert len(doc["sides"])==2
    def decode(y,cap):
        assert len(y["text"])==y["n"]<=cap and all(8<=x<4096 for x in y["text"])
        assert (y["n"]==cap)==(y["reason"]=="limit")
        return codec.decode([x-8 for x in y["text"]])
    exact=True
    rows=[]
    same=0
    for i,side in enumerate(doc["sides"]):
        exact=exact and side["same"] and side["delta"]==0.
        for case,y,z in zip(cases(i),side["replies"],side["follow"],strict=True):
            j=case["index"]
            other=doc["sides"][1-i]["replies"][j]
            if not i:
                same+=int(y==other)
            d=assess(case,decode(y,LIMIT),y["reason"],decode(z,48),z["reason"])
            rows.append(dict(run=run,index=j,side=i,prefix=common(y["text"],other["text"]),**d))
    header=dict(run=run,seed=c["seed"],sets=len(SCENES),replay=exact,identical=same,**pairs(rows),
                seconds=doc["seconds"],weights=doc["weights"],packet=doc["packet"])
    return header,rows


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    results=[]
    details=[]
    for p in sorted(report.DATA.glob("v2workspace*/prop_*.json")):
        run=p.stem.removeprefix("prop_")
        assert re.fullmatch(r"(?:glint|fleck|spine)wide[123]",run)
        doc,meta=[report.read(f.relative_to(report.DATA)) for f in (p,p.with_name(run+".json"))]
        header,rows=evaluate(run,doc,meta,codec)
        results.append(header)
        details.extend(rows)
    if results:
        assert len({r["run"] for r in results})==len(results)
        report.output("books_prop.csv",results)
        report.output("books_prop_topics.csv",details)
    return {v["run"]:v for v in results}


if __name__=="__main__":
    print(len(emit()),"fits checked")
