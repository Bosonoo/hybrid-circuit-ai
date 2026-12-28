"""PLAINREAD. Audit exact early/late lesson reuse separately from plausibility."""
from pathlib import Path
import sys,json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from brocade_events import SCENES
from brocade_counts import sentences
from midscene_cases import rehearsal,extra,STEPS
from plainread_counts import rows,RATINGS,pin,output,buckets

LESSONS=[(item,p,a,e)for item in SCENES for p,a,e in SCENES[item].lessons]


def exposure(i):
    freq=Counter()
    for j in range(1,STEPS+1):
        if extra(j):
            for t in rehearsal(i,j):
                req,temp,kind,who,_=t[4]
                n,=[n for n,(item,*story)in enumerate(LESSONS)if all(s in temp for s in story)]
                assert who[0]==LESSONS[n][0]
                freq[n]+=1
    assert sum(freq.values())==480 and len(LESSONS)==36
    return freq


def words(line):
    return tuple(x.lower()for seq in sentences(line)for x in seq)


def matches(card):
    lines={tuple(x.lower()for x in s)for s in sentences(card["story"])}
    tokens=words(card["story"])
    tool=card["tool"]
    matches=[[],[],[]]
    for n,(item,p,a,e)in enumerate(LESSONS):
        if words(p)in lines:matches[0].append(n)
        act=words(a.replace("~",tool))
        if any(tokens[k:k+len(act)]==act for k in range(len(tokens))):matches[1].append(n)
        if words(e)in lines:matches[2].append(n)
    return matches


def summary(data):
    results=[]
    src=list(rows("items","plainread"))
    assert len(src)==len(data)
    for s,v in zip(src,data,strict=True):
        assert pin(s)==v["source"]
        assert all(s[k]==v[k]for k in ("seed","arm","panel","j","card","passed"))
        assert (v["same"]<=v["problem"]<=1 and v["same"]<=v["effect"]<=1 and
                v["triple"]<=v["same"]and v["correct"]<=v["same"])
    for (i,a),g in buckets(data,"seed","arm").items():
        assert len(g)==40
        for subset in ("all","success","miss"):
            chosen=[v for v in g if subset=="all"or bool(v["passed"])==(subset=="success")]
            sums={k:sum(r[k]for r in chosen)for k in
                  ("problem","available","effect","same","correct","triple","triple_correct","in_additional")}
            results.append(dict(seed=i,arm=a,group=subset,n=len(chosen),distinct=len({r["card"]for r in chosen}),**sums))
    return results


def build(h):
    from plainread_mask import folder
    data=[]
    for i in sorted(RATINGS):
        path=folder(h)/f"cards{i}.jsonl"
        assert path.resolve()==path
        cards=[json.loads(s)for s in path.read_bytes().splitlines()]
        assert pin(cards)==RATINGS[i][0]
        freq=exposure(i)
        for v in rows("items","plainread"):
            if v["seed"]!=i:continue
            card=cards[v["card"]-1]
            tool=card["tool"]
            p,a,e=matches(card)
            same=set(p)&set(e)
            full=same&set(a)
            correct={n for n,(item,*_)in enumerate(LESSONS)if item==tool}
            count=sum(freq[n]for n in same)if v["arm"]!="original"else 0
            data.append(dict(**{k:v[k]for k in ("seed","arm","panel","j","card","passed")},
                source=pin(v),lesson=pin([p,a,e]),problem=int(bool(p)),available=int(bool(correct&set(p))),
                effect=int(bool(e)),same=int(bool(same)),correct=int(bool(same&correct)),
                triple=int(bool(full)),triple_correct=int(bool(full&correct)),
                in_additional=int(count>0),demonstrations=count))
    results=summary(data)
    output("plainread_source_001.csv",data)
    output("plainread_reuse_001.csv",results)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)==2:build(Path(sys.argv[1]))
    totals=summary(list(rows("source","plainread")))
    assert totals==list(rows("reuse","plainread"))
    for v in totals:
        if v["group"]=="success":print("PLAINREAD",v)
