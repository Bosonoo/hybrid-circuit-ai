"""BOOKLET. Recount matched sentence fragments on synthetic stories. No text or weights needed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import Counter
from statistics import median
from loom_counts import rows, buckets
from proscenium_cases import pin, deck, COURSES, ARMS
from proscenium_counts import BITS


def summarize(items):
    prior = {(r["seed"],r["course"],r["arm"],r["n"]):r for r in rows("visits","proscenium")}
    out = []
    for (i,c,a),group in buckets(items,"seed","course","arm").items():
        assert [v["n"] for v in group] == [n for n,x in enumerate(deck(i)) if x["scene"]!="cancel"]
        for v in group:
            old = prior[i,c,a,v["n"]]
            assert (old["narrative"],old["complete"],old["scene"]) == (v["accepted"],v["complete"],v["scene"])
            assert old["narrative"] <= min(old[b] for b in BITS)
            assert v["original"] <= v["action"] <= v["ordered"] <= min(v["issue"],v["result"])
            assert all(v[k] in (0,1) for k in ("own_full","own_cast","original","ordered"))
        for mixed in (0,1):
            g = [v for v in group if (v["scene"]!="direct")==mixed]
            assert len(g) == (48 if mixed else 24)
            for accepted in (0,1):
                selected = [v for v in g if not accepted or v["accepted"]]
                lengths = [x["size"] for x in selected]
                unique = Counter(x["clean"] for x in selected)
                different = {}
                for x in selected:
                    different.setdefault((x["j"],x["clean"]),x)
                report = dict(seed=i,course=c,arm=a,history="mixed" if mixed else "direct",
                    scope="accepted" if accepted else "all",n=len(selected),unique=len(unique),
                    cards=len(different),typical10=round(10*median(lengths)) if lengths else 0,
                    maximum=max(lengths,default=0),distinct_ordered=sum(v["ordered"] for v in different.values()),
                    distinct_action=sum(v["original"] for v in different.values()))
                for k in ("accepted","complete","silent","ordered","original","own_full","own_cast","next_full","next_cast"):
                    report[k]=sum(v[k] for v in selected)
                out.append(report)
    assert len(out)==len({v["seed"] for v in items})*len(COURSES)*len(ARMS)*4
    return out


def verify():
    table = list(rows("items","booklet"))
    scores = summarize(table)
    assert table and scores == list(rows("scores","booklet"))
    for s in scores:
        if s["arm"]=="joint" and s["scope"]=="accepted":
            print("BOOKLET",s["seed"],s["course"],s["history"],
                *(s[k] for k in ("n","cards","ordered","original","own_full","own_cast")))


if __name__=="__main__": verify()
