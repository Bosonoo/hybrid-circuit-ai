"""Audit long and short replies and four responses to the very same topic.
Use Python 3.10+, no external packages, user text or models. Run in V2 folder.
"""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_evidence import ROOT,inputs,save

SEEDS=("1","2","3")
VIEWS=("original","plain","rival")
ARMS=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")
OTHER=("wait","topic","clarify","correct")
FOLLOW=("item","job","change_ack","change_prop","change_name","sham_ack","sham_prop","sham_name")
LONG=("long","xlong")
MAIN=("ended","diverse","source","anchored","trade","strict")
PARTS=("early","late","alone","job","use")
KEYS=("view","arm","seed","mode","index")


def key(row):
    return tuple(row[x] for x in KEYS)


def sealed(rows):
    index={key(r):r for r in rows}
    assert len(index)==len(rows)
    return index


def grade(r,s):
    def n(k):
        return int(r[k])
    assert key(r)==key(s) and all(r[x]==s[x] for x in ("nwords","through"))
    assert n("index")==2*n("pair")+n("side")
    words=n("nwords")
    long=r["mode"] in LONG
    cover,span=int(s["all8"]),int(s["all_longest"])
    assert 0<=cover<=words and 0<=span<=words
    ended=n("stopped_reply") and (words>=1200 if long else 15<=words<=180)
    diverse=ended and (not long or float(r["variety"])>=.9)
    screen=span<32 and cover*100<=15*words and words>0
    source=diverse and screen
    early=int(0<n("name_first")<=900 and 0<n("item_first")<=900)
    late=int(n("name_last")>900 and n("item_last")>900)
    assert n("early")==early and n("late")==late
    bits=dict(early=early,late=late,alone=int(n("alternative")==0),job=n("job"),use=n("use"))
    objects=early and (late or not long) and bits["alone"]
    anchored=source and objects
    trade=anchored and n("job") and n("use")
    replies=sum(n("get_"+k) for k in FOLLOW)
    changing=n("get_change_prop") and n("get_sham_prop")
    strict=trade and replies==len(FOLLOW)
    assert n("ok")==int(bool(diverse and objects))
    assert n("needed")==int(bool(n("ok") and n("job") and n("use")))
    assert n("all_answers")==int(replies==8) and n("switch")==changing
    assert n("through")==n("needed")*n("all_answers")
    assert int(s["strict"])==int(bool(strict))
    return dict(words=words,overlap=cover,span=span,ended=int(ended),diverse=int(diverse),
                source=int(source),anchored=int(anchored),trade=int(trade),strict=int(strict),
                **bits,parts=sum(bits.values()),answers=replies,switch=changing,all8=n("all_answers"),
                through=n("through"),proof=r["proof"])


def priority(row):
    assert row["source"] and row["words"]
    return (-row["parts"],-row["answers"],-row["controls"],
            Fraction(row["overlap"],row["words"]),row["j"],row["seed"],row["view"],row["arm"])


def pick(rows):
    candidates=[r for r in rows if r["source"]]
    return min(candidates,key=priority) if candidates else None


def control(seed,receipts,summary):
    flags={}
    for v in VIEWS:
        original=v=="original"
        table="spindle_details_after" if original else "hinge_detail_"+v
        for z in inputs(table+seed,receipts):
            assert z["seed"]==seed
            if z["mode"] not in OTHER:
                continue
            if original:
                assert z["model"].endswith(seed) and z["phase"]=="after"
                a=z["trial"]+z["model"][:-1]
            else:
                assert z["view"]==v
                a=z["arm"]
            k=(v,a,seed,z["mode"],z["index"])
            assert k not in flags and a in ARMS
            flags[k]=int(z["passed"])
        for a in ARMS:
            for label in OTHER:
                cases=[flags[v,a,seed,label,str(j)] for j in range(12)]
                assert sum(cases)==int(summary[v,a,seed,label]["passed"])
    return flags


def combine(pair,proof):
    long,short=pair
    out=dict(long,short=short["strict"],short_end=short["ended"],
             length=int(long["ended"] and short["ended"]))
    out["both"]=out["strict"]*out["short"]
    out.update(proof)
    out["controls"]=sum(proof.values()) if proof else -1
    out["other"]=int(out["controls"]==4) if proof else -1
    out["full"]=out["both"]*out["other"] if proof else -1
    return out


def panel(rows,transfer):
    assert [r["j"] for r in rows]==list(range(12))
    columns=(*MAIN,*PARTS,"switch","all8","through","short","short_end","length","both")
    fields=columns if transfer else (*columns,*OTHER,"other","full")
    counts={label:sum(r[label] for r in rows) for label in fields}
    for label in ("strict","both") if transfer else ("strict","both","other","full"):
        counts[label+"_pairs"]=sum(a[label]*b[label] for a,b in zip(rows[::2],rows[1::2],strict=True))
    best=pick(rows)
    return dict(n=len(rows),**counts,best=best["j"] if best else -1)


def recount():
    out=defaultdict(list)
    receipts=out["receipts"]
    totals={(r["view"],r["arm"],r["seed"],r["mode"]):r for r in inputs("hinge_panels",receipts)}
    cohorts={(r["view"],r["arm"],r["seed"],r["mode"]):r for r in inputs("hinge_stories",receipts)}
    for seed in SEEDS:
        if not (ROOT/("hinge_reuse_"+seed+".csv")).is_file():
            continue
        d=sealed(inputs("hinge_drafts_"+seed,receipts))
        s=sealed(inputs("hinge_reuse_"+seed,receipts))
        assert d.keys()==s.keys() and len(s)==576
        flags=control(seed,receipts,totals)
        for v in VIEWS:
            for a in ARMS:
                for label,long,short in (("primary","long","short"),("transfer","xlong","xshort")):
                    meta=dict(seed=seed,view=v,arm=a)
                    cells=[]
                    for j in range(12):
                        def at(k):
                            return (v,a,seed,k,str(j))
                        proof={k:flags[at(k)] for k in OTHER} if label=="primary" else {}
                        values=combine([grade(d[at(k)],s[at(k)]) for k in (long,short)],proof)
                        cells.append(dict(**meta,j=j,**values))
                    group=panel(cells,label=="transfer")
                    for mode,old in ((long,"strict"),(short,"short")):
                        assert int(cohorts[v,a,seed,mode]["strict"])==group[old]
                    out[label+"_rows"].extend(cells)
                    out[label].append(dict(**meta,**group))
    for k in ("primary","transfer"):
        assert out[k] and len(out[k])%12==0
        best=pick([r for r in out[k+"_rows"] if r["arm"].endswith("large")])
        if best:
            out[k+"_reading"].append(best)
    return out


if __name__=="__main__":
    for name,rows in recount().items():
        if rows:
            save("narrator_"+name,rows)
            print(name,len(rows))
