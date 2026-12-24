"""CROSSDECK. Recompare lesson overlap with the frozen cyclic control. No public text."""
from collections import Counter
import csv
from pathlib import Path
import statistics
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import deedbook_scores as d

HERE=Path(__file__).resolve().parent


def table(k,i):
    out=[]
    for path in sorted((HERE/"metrics").glob("deedbook_"+k+"_*.csv")):
        with path.open("r",encoding="utf8",newline="")as f:
            out.extend(r for r in csv.DictReader(f) if int(r["seed"])==i and r["arm"]=="pair")
    return out


def evidence(i):
    a,=table("runs",i)
    ref=Path(f"v2foreshadow{i}/deck.json")
    folder=d.ship.site(Path(),i)/"pair"
    x,y=[folder/(s+".json")for s in ("exam","replay")]
    header=d.report.read(ref)
    proof=d.report.read(x)["proof"]
    assert d.report.read(y)["proof"]==proof
    assert d.hashed(x)==a["exam"] and d.hashed(y)==a["replay"] and d.hashed(ref)==a["deck"]
    assert (proof["seed"],proof["arm"])==(i,"pair")and proof["scripts"]==d.ship.scripts()
    practice=[s for b in d.g.cases.generate(i) for row in b for _,s,goal in row if goal[-1]==2]
    assert len(practice)==3584
    assert d.g.mark(d.g.raw(practice))==a["library"]==header["stories"]
    rows=table("stories",i)
    assert len(rows)==16 and len({(r["panel"],r["case"])for r in rows})==16
    generated=[]
    for r in rows:
        tag=r["panel"]+"_%02d"%int(r["case"])
        file=folder/(tag+".json")
        record=d.report.read(file)
        assert d.hashed(file)==proof["cases"][tag]==r["receipt"]
        visits=record["visits"]
        content=visits[2]["sent"] if len(visits)>=3 else ""
        assert int(r["submitted"])==int(bool(content)) and d.w.stamp(content)==r["story"]
        assert len(d.g.grade.sentences(content))==int(r["lines"])
        generated.append(content)
    return practice,generated


def normalized(raw):
    return [" ".join(d.words(v))for v in raw]


def spans(deck,n):
    for row in deck:
        for j in range(0,len(row)-n+1):yield tuple(row[j:j+n])


def collect():
    order=(1,2,3)
    src={i:evidence(i)for i in order}
    books={i:[d.g.grade.sentences(q)for q in s[0]]for i,s in src.items()}
    writers={i:[d.g.grade.sentences(q)for q in s[1]]for i,s in src.items()}
    totals=[]
    for n in range(1,6):
        counters={i:Counter(spans(books[i],n))for i in order}
        for tag,source,shift in (("lesson_next",books,1),("writer_own",writers,0),("writer_next",writers,1)):
            overall=[]
            for i in order:
                target=(i-1+shift)%3+1
                ref=counters[target]
                examples=list(spans(source[i],n))
                values=[ref.get(q,0)for q in examples]
                def stats(k,lst,counts):
                    return dict(seed=k,form=tag,n=n,total=len(lst),hits=sum(x>0 for x in counts),
                                distinct=len(set(lst)),unique_hits=len({k for k,v in zip(lst,counts)if v}),
                                common=sum(x>=100 for x in counts),median=statistics.median(counts),
                                hit_median=statistics.median([x for x in counts if x]or[0]))
                totals.append(stats(i,examples,values))
                overall.extend(zip(examples,values))
            texts,frequencies=zip(*overall)
            totals.append(stats(0,texts,frequencies))
    whole=[]
    which=[set(spans(books[i],1))for i in order]
    for seed in (1,2,3,0):
        cases=order if not seed else (seed,)
        stories=[s for j in cases for s in normalized(src[j][1])]
        old=0
        for i in cases:
            reference=set(normalized(src[i][0]))
            old+=sum(q in reference for q in normalized(src[i][1]))
        all3=only=total=0
        for i in cases:
            for q in spans(writers[i],1):
                good=[q in each for each in which]
                all3+=all(good)
                only+=sum(good)==1 and good[i-1]
                total+=1
        whole.append(dict(seed=seed,learners=len(cases),cases=len(stories),stories=sum(map(bool,stories)),unique=len(set(stories)-{""}),
                          whole=old,sentences=total,all_decks=all3,only_own=only))
    return totals,whole


def emit(write=False):
    totals,whole=collect()
    if write:
        d.report.output("crossdeck_spans_001.csv",totals)
        d.report.output("crossdeck_stories_001.csv",whole)
    print("CROSSDECK",whole)
    print([(r["form"],r["n"],r["hits"],r["total"],r["median"])for r in totals if not r["seed"]])
    print([r for r in totals if r["form"]=="writer_own" and r["seed"]==0 and r["n"]==1])
    print([(r["hits"],r["total"])for r in totals if r["form"]=="lesson_next" and r["n"]==1])


if __name__=="__main__":emit("--write" in sys.argv)
