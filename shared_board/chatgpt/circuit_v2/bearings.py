"""BEARINGS. How much could any selector recover from the two recorded wordings?
Only public rows. No inference, fitting, candidate list or real actions.
"""
import argparse
import csv
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import violin_cases as v

TABLES=ROOT/"metrics"
DS=("direct","alternate","either","both")
QUESTIONS=v.QUERIES
DEST={v.signature(x) for x in (*v.ROUTES,v.HOME)}
RED=v.COLOURS[0]


def source(name):
    paths=sorted(TABLES.glob(name+"_[0-9]*.csv"))
    assert paths,name
    for p in paths:
        with p.open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)


def key(r):
    return r["actor"],int(r["seed"]),r.get("course","frozen")


def joined():
    """Do not equate different histories, actors, tellings or practice courses."""
    results={}
    totals={}
    block=defaultdict(dict)
    for prefix in ("violin","portage"):
        for r in source(prefix+"_results"):
            k=key(r)
            assert k not in results
            results[k]=int(r["verified"] if "verified" in r else r["confirmed"])
        for r in source(prefix+"_panels"):
            k=(*key(r),r["telling"],r["wording"])
            assert k not in totals
            totals[k]=int(r["correct"]),int(r["all_eight"])
        for r in source(prefix+"_items"):
            k=key(r)
            x=r["telling"],r["wording"],int(r["j"]),QUESTIONS.index(r["question"])
            assert x not in block[k] and len(r["prefix"])==64
            assert r["word"]==v.signature(v.gold(x[2])[x[3]])
            assert int(r["correct"])==int(r["answer"]==r["word"] and not int(r["limit"]))
            block[k][x]=r
    assert set(results)==set(block) and len(totals)==4*len(block)
    for k,group in sorted(block.items()):
        assert len(group)==2048
        for chapter in v.TELLINGS:
            for w in v.WORDINGS:
                lines=[[int(group[chapter,w,j,q]["correct"]) for q in range(8)] for j in range(64)]
                assert totals[*k,chapter,w]==(sum(map(sum,lines)),sum(map(all,lines)))
        yield dict(actor=k[0],seed=k[1],course=k[2],verified=results[k]),group


def merge(a,b):
    assert a["prefix"]==b["prefix"] and a["word"]==b["word"]
    p,q=int(a["correct"]),int(b["correct"])
    lost=1-max(p,q)
    return dict(direct=p,alternate=q,either=max(p,q),both=p*q,gains=(1-p)*q,losses=p*(1-q),
        equal=int(a["answer"]==b["answer"]),miss=lost,
        lost_top5=lost*max(int(a["among_five"]),int(b["among_five"])),
        direct_outside=1-int(a["domain"]),alternate_outside=1-int(b["domain"]),
        direct_place=int(a["answer"] in DEST),alternate_place=int(b["answer"] in DEST))


def components(s,j):
    """Scores for one selection rule. 'Either' has an examiner for each question."""
    assert len(s)==8 and all(x in (0,1) for x in s)
    ans=v.gold(j)
    different=int(ans[4]!=ans[5])
    still_red=int(ans[3]==RED)
    # If still in red, the other route is the hypothetical route of the first case.
    if still_red:
        assert ans[1]!=RED and ans[2]==RED and ans[6]==ans[4]!=ans[7]
    source=s[3]*s[6]*still_red
    both_routes=source*s[1]*s[7]
    return dict(answers=sum(s),complete=int(all(s)),timeline=int(all(s[:3])),
        current=s[3],effects=int(all(s[4:])),where=s[4],think=s[5],place_belief=s[4]*s[5],
        separate=different*s[4]*s[5],same=(1-different)*s[4]*s[5],
        still_red=still_red,red_ready=source,red_missing=source*(1-s[4]),
        routes_ready=both_routes,routes_missing=both_routes*(1-s[4]))


def compare(a,b):
    move=int(a["word"]!=b["word"])
    different=int(a["answer"]!=b["answer"])
    both=int(a["correct"])*int(b["correct"])
    return dict(events=move,responded=move*different,right=move*both,
                invariant=1-move,disturbed=(1-move)*different,stable_right=(1-move)*both)


def summarize(label,group):
    report=defaultdict(list)
    lookup=defaultdict(set)
    for t in v.TELLINGS:
        z=dict(**label,telling=t)
        tasks=[Counter() for _ in QUESTIONS]
        score={k:Counter() for k in DS}
        for j in range(64):
            assert len({group[t,w,j,q]["prefix"] for w in v.WORDINGS for q in range(8)})==1
            pairs=[merge(*(group[t,w,j,q] for w in v.WORDINGS)) for q in range(8)]
            for c,r in zip(tasks,pairs,strict=True):
                c.update(r)
            for d in DS:
                row=components([r[d] for r in pairs],j)
                score[d].update(row)
                if row["complete"]:
                    lookup[t,d].add(j)
        for q,r in enumerate(tasks):
            assert r["direct"]+r["gains"]==r["alternate"]+r["losses"]==r["either"]
            report["queries"].append(dict(**z,question=QUESTIONS[q],n=64,**r))
            for w in v.WORDINGS:
                for bit,name in enumerate(v.AXES):
                    n=Counter()
                    for j in range(64):
                        k=j^(1<<bit)
                        if j<k:
                            n.update(compare(group[t,w,j,q],group[t,w,k,q]))
                    assert n["events"]+n["invariant"]==32
                    report["changes"].append(dict(**z,question=QUESTIONS[q],wording=w,axis=name,**n))
        for d,r in score.items():
            assert r["still_red"]==16 and r["separate"]<=16 and r["same"]<=48
            report["scores"].append(dict(**z,rule=d,n=64,**r))
        left=score["direct"]
        opt=score["either"]
        assert score["both"]["answers"]<=min(left["answers"],score["alternate"]["answers"])
        report["limits"].append(dict(**z,starts=64,main=left["answers"],alternate=score["alternate"]["answers"],
           recovered=opt["answers"]-left["answers"],spoiled=sum(r["losses"] for r in tasks),
           ever=opt["answers"],stable=score["both"]["answers"],complete=left["complete"],
           best=opt["complete"],all_versions=score["both"]["complete"],
           paired_opposites=opt["separate"],possible=int(opt["complete"]>=48)))
    for d in DS:
        report["shared"].append(dict(**label,rule=d,
              shared=len(set.intersection(*(lookup[t,d] for t in v.TELLINGS)))))
    return report


def generate():
    table=defaultdict(list)
    for label,group in joined():
        for name,rows in summarize(label,group).items():
            table[name].extend(rows)
    return table


def main(build):
    for name,rows in sorted(generate().items()):
        stream=io.StringIO()
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        actual=stream.getvalue()
        p=TABLES/("bearings_"+name+".csv")
        assert len(actual.encode())<950000
        if build:
            p.write_text(actual,encoding="utf8",newline="\n")
        assert p.read_text(encoding="utf8")==actual
        print(name,len(rows),v.signature(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",action="store_true")
    main(cli.parse_args().build)
