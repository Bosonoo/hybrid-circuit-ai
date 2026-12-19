"""Search each unedited first story and its short counterpart for training spans.

No candidate selection. This program is used only after all generations.
Indices are private, never visible to the model.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_stream import digest
from overlap_grade import setup,files
from overlap_text import TOKEN,SIZE,HOME,opened,matches,symbols
from vellum_cases import TOPICS,stamp
import checkpoint


def readings(name,codec):
    _,_,info=setup(name)
    path=files(name).with_name("vellum_"+name+".json")
    record=report.read(path.relative_to(report.DATA))
    assert record["packet"]==stamp() and record["weights"]==info["output"]
    fixed=dict(run=name,weight=info["output"],parents=info["parents"],source=digest(path),
               shards=info["shards"],audits={},rows=[])
    for style in ("long","short"):
        assert len(record["results"][style])==len(TOPICS)
        for j,r in enumerate(record["results"][style]):
            assert all(8<=v<4096 for v in r["text"])
            terms=TOKEN.findall(codec.decode([v-8 for v in r["text"]]).encode().lower())
            x=dict(topic=j,style=style,ended=r["reason"]=="end",n=len(terms),matches={})
            fixed["rows"].append(x)
            yield fixed,x,terms


def check(runs,label,codec):
    path=checkpoint.private(label)
    if path.exists():
        raise FileExistsError("evidence")
    queries=defaultdict(list)
    combined={}
    for name in runs:
        assert name not in combined
        for record,row,terms in readings(name,codec):
            combined[name]=record
            ids=symbols(terms)
            for k in record["shards"]:
                queries[k].append((record,row,terms,ids))
    for j,(k,tasks) in enumerate(sorted(queries.items())):
        ref=opened(k)
        signature=digest(HOME/k/"manifest.json")
        for record,x,terms,ids in tasks:
            record["audits"][k]=signature
            ranges=matches(terms,ref,ids)
            if ranges:
                x["matches"][k]=ranges
        del ref
        if j%12==0:
            print("compared",j+1,len(queries),flush=True)
    path.mkdir(exist_ok=False)
    checkpoint.record(path/"reuse.json",dict(window=SIZE,items=list(combined.values())))


def score(n,match):
    covered=set()
    longest=0
    for rows in match.values():
        for a,b in rows:
            assert 0<=a<=b-SIZE and b<=n
            covered.update(range(a,b))
            longest=max(longest,b-a)
    return dict(words=n,overlap=len(covered),max12=longest,
                fraction=len(covered)/max(1,n),manual=longest>24 or len(covered)>.10*n)


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    summaries={}
    for p in sorted(report.DATA.glob("v2velreuse*/reuse.json")):
        record=report.read(p.relative_to(report.DATA))
        assert record["window"]==SIZE
        for evidence in record["items"]:
            name=evidence["run"]
            assert set(evidence["shards"])==set(evidence["audits"])
            for k,h in evidence["audits"].items():
                assert k in setup_names() and h==digest(HOME/k/"manifest.json")
            for (ref,row,terms),x in zip(readings(name,codec),evidence["rows"],strict=True):
                for key in ("source","parents","shards","run","weight"):
                    assert ref[key]==evidence[key]
                for key in ("n","topic","style","ended"):
                    assert x[key]==row[key]
                assert set(x["matches"])<=set(evidence["shards"])
                tag=(name,x["style"],x["topic"])
                summary=dict(run=name,style=x["style"],topic=x["topic"],ended=x["ended"],
                             **score(len(terms),x["matches"]))
                assert summaries.setdefault(tag,summary)==summary
    if summaries:
        report.output("books_vellum_overlap.csv",list(summaries.values()))
    print(len(summaries),"long and short answers",sum(r["manual"] for r in summaries.values()),"to inspect")


def setup_names():
    from overlap_text import GROUPS
    return {f"{key}_{i:03d}" for key,n in GROUPS.items() for i in range(n)}


if __name__=="__main__":
    from tokenizers import Tokenizer
    cli=argparse.ArgumentParser()
    cli.add_argument("--label")
    cli.add_argument("runs",nargs="*")
    args=cli.parse_args()
    if args.runs:
        assert args.label and args.label.startswith("v2velreuse")
        check(args.runs,args.label,Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json")))
    emit()
