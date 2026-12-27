"""MASQUERADE. Pure public recount of paired opening and response evidence."""
from pathlib import Path
import sys, itertools
sys.path.insert(0, str(Path(__file__).resolve().parent))
from loom_counts import buckets, rows
from hemstitch_cases import pin

NAME = "masquerade"
PANELS = ("familiar", "values")
MODES = [("origin",0),("identity",0)] + list(itertools.product(
    ("people","places","both","crossed"), (1,2,3)))
FLAGS = ("first","second","edges","four","item1","item2","spelling1","spelling2","signals",
         "supply1","supply2","supplied","answer1","answer2","delivered","heldback","rescued")


def references():
    return {(r["seed"],r["panel"],r["j"]): r for r in rows("visits","patchwork")
            if r["arm"]=="mixed" and r["mode"]=="normal" and r["panel"] in PANELS}


def grade(items):
    ref = references()
    z = buckets(items,"seed","panel","mode","draw")
    assert set(z) == {(i,p,a,k)for i in (1,2,3) for p in PANELS for a,k in MODES}
    report = []
    for (i,p,a,k), people in sorted(z.items()):
        base=z[i,p,"origin",0]
        assert [r["j"]for r in people]==list(range(48))
        def count(name):return sum(r[name]for r in people)
        got={"seed":i,"panel":p,"mode":a,"draw":k}
        for row,other in zip(people,base,strict=True):
            j=row["j"]
            prev=ref[i,p,j]
            assert all(row[x] in (0,1)for x in FLAGS)
            assert row["answer1"]==prev["holder"] and row["answer2"]==prev["place"]
            assert row["delivered"]==prev["facts"]==row["answer1"]*row["answer2"]
            assert row["edges"]==row["first"]*row["second"]>=row["four"]
            assert row["signals"]==row["spelling1"]*row["spelling2"]
            assert row["supplied"]==row["supply1"]*row["supply2"]
            assert (row["heldback"],row["rescued"])==(row["signals"]*(1-row["delivered"]),
                                                     row["delivered"]*(1-row["signals"]))
            assert row["line"]==other["line"] and row["previous"]==prev["proof"]
            if a=="identity":
                assert row["state"]==other["state"] and all(row[x]==other[x]for x in FLAGS)
        got.update({x:count(x) for x in FLAGS})
        for f in ("edges","signals","supplied"):
            for term,u in (("gain",1),("lost",-1)):
                got[f+"_"+term]=sum(b[f]-q[f]==u for b,q in zip(people,base,strict=True))
            assert got[f]-sum(row[f]for row in base)==got[f+"_gain"]-got[f+"_lost"]
        report.append(got)
    outcomes=[]
    for i in (1,2,3):
        def total(a,k):
            return sum(r[k]for r in report if r["seed"]==i and r["panel"]=="values"and r["mode"]==a)
        d=total("both","edges")-3*total("origin","edges")
        cross=total("both","edges")-total("crossed","edges")
        outcomes.append(dict(seed=i,draws=3,edge_delta=d,signal_delta=total("both","signals")-
                       3*total("origin","signals"),category_delta=cross,large=int(d>=24),
                       category=int(cross>=24),proof=pin([r for r in report if r["seed"]==i])))
    return report,outcomes


def decision(outcomes):
    assert [r["seed"]for r in outcomes]==[1,2,3]
    return (sum(x["large"]for x in outcomes)>=2 and min(x["edge_delta"]for x in outcomes)>=0,
            sum(x["category"]for x in outcomes)>=2)


def verify():
    items=list(rows("items",NAME))
    result,decision_rows=grade(items)
    assert result==list(rows("summary",NAME)) and decision_rows==list(rows("decision",NAME))
    assert len(items)==48*len(MODES)*2*3
    print("MASQUERADE",len(items),"repeated observations","lexical and role criteria",decision(decision_rows))


if __name__=="__main__":
    verify()
