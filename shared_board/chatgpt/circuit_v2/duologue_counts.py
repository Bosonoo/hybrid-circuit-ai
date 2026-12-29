"""DUOLOGUE. Count complete paths, conflicting messages and quiet errors separately."""
from pathlib import Path
from unittest.mock import patch
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prompter_counts as route
import chorus_counts as rec
from prompter_counts import rows,buckets,pin
from chorus_counts import fc,deck

ARMS=("together","equal","shifted")
TEST=("control",*ARMS)
MODES=("direct","original",*TEST)
RAW=(*route.RAW,"readers","quotes")
PAIRS=(("equal","together","equal"),("specific","shifted","equal"))


def paths(table):
    with patch.multiple(route,MODES=MODES,ARMS=ARMS,STEPS=4096):report=route.total(table)
    started={(r["seed"],r["arm"]):r for r in rows("fits","cantilever")}
    for fit in table["fits"]:
        before=started[fit["seed"],"middlecov"]
        assert all(fit[k]==before[k]for k in ("initial","base","order","practice","old"))
        assert before["file"]==fit["control"]and before["pieces"]==fit["base_words"]
        assert before["material"]==fit["earlier"]
    wanted={r["seed"]for r in table["runs"]}
    for kind,label,drop in (("items","mode",()),("queries","mode",()),("turns","mode",("activity",)),
                            ("opposed","mode",("choices",)),("commands","arm",())):
        a=[r for r in table[kind]if r[label]=="control"]
        b=[r for r in rows(kind,"cantilever")if r["seed"]in wanted and r[label]=="middlecov"]
        assert a
        for left,right in zip(a,b,strict=True):
            assert left.keys()==right.keys()
            assert all(left[k]==right[k]for k in left if k not in (*drop,label)),kind
    for record in table["steps"]:
        assert record["voice"]>0 and record["terms"]>=record["voice"]and record["align"]>=0
        if record["arm"]=="together":assert not record["align"]
        a=record["objective"]+record["sweep"]+record["command2"]+.05*record["align"]
        assert abs(3*record["total"]-a)<6
    return report


def assess(i,items):
    # Keep the original threshold for each of the two separate confirmation decks.
    signals={};tests={}
    report=defaultdict(list)
    for p,d in (("confirm",deck.prior),("new",deck)):
        source=[dict(q,panel="confirm")if q["panel"]==p else q
                for q in items if q["panel"]in ("old","transfer","fresh",p)]
        def comparison(j,ids,summary):
            assert j==i
            signals[p]=ids
            with patch.multiple(rec,TESTS=PAIRS,ARMS=TEST):
                return rec.compare(j,ids,summary,d)
        with patch.multiple(fc,ARMS=TEST,deck=d,compare=comparison):r=fc.assess(i,source)
        tests[p]=r
        for k in ("summary","gates","paired","patterns","positions"):
            for row in r[k]:
                if p=="new" and row.get("panel","confirm")!="confirm":continue
                report["voice_"+k].append(dict(stage=p,**row))
    def quiet(a):
        left,right=[signals[k][a][2]for k in ("confirm","new")]
        earlier=lambda u:{v for v in u if v[0]!="confirm"}
        assert earlier(left)==earlier(right)
        return left|{("new",*v[1:])for v in right if v[0]=="confirm"}
    for a in TEST:
        one,two=[[r for r in tests[p]["gates"]if r["arm"]==a][0]for p in ("confirm","new")]
        assert one["old"]==two["old"]
        report["audition"].append(dict(seed=i,arm=a,old=one["old"],confirm=one["confirm"],new=two["confirm"],
              unseen=one["new"],other=two["new"],unsafe=len(quiet(a)),eligible=one["passed"]*two["passed"]))
    for _,b,a in PAIRS:
        first,later=[[r for r in tests[p]["paired"]if r["base"]==b][0]for p in ("confirm","new")]
        assert first["arm"]==later["arm"]==a
        earlier=min(first["transfer_gain"],first["fresh_gain"])
        q,w=quiet(a),quiet(b)
        ok=int(first["gain"]>=8 and first["new_gain"]>=2 and earlier>=0 and not q-w
               and later["gain"]>0 and later["new_gain"]>=0)
        report["known"].append(dict(seed=i,arm=a,base=b,confirm=first["gain"],new=first["new_gain"],
                    broad=earlier,second=later["gain"],unseen=later["new_gain"],before=len(w),after=len(q),
                    added=len(q-w),repaired=len(w-q),criterion=ok))
    return report

def total(t):
    base=paths({k:t[k]for k in route.RAW})
    out=defaultdict(list,base)
    starts=[r["seed"]for r in t["runs"]]
    assert starts==[r["seed"]for r in t["readers"]]
    for s in t["readers"]:
        i=s["seed"]
        z=[r for r in t["quotes"]if r["seed"]==i]
        assert s["quotes"]==pin(z)and len(z)==4*171
        before=[r for r in rows("items","chorus")if r["seed"]==i and r["arm"]=="together"]
        assert len(before)==171
        for a in TEST:
            for r,k in zip(before,[b for b in z if b["arm"]==a],strict=True):
                assert all(k[q]==r[q]for q in ("panel","index","text","signals"))
        joint=assess(i,z)
        for k,v in joint.items():out[k].extend(v)
        def pick(k,a):return next(q for q in base[k]if q["seed"]==i and q["mode"]==a)
        evidence=all(q["criterion"]for q in joint["known"])
        for q in joint["audition"]:
            a=q["arm"]
            path=pick("gates",a)
            early=next((u for u in base["harm"]if u["seed"]==i and u["mode"]==a and u["ref"]=="control"),None)
            added,lost,repaired=(0,0,0)if a=="control"else (early["unsafe_gain"],early["mixed_lost"],early["mixed_gain"])
            held=int(path["absolute"]and path["retained"]and not path["unsafe"]and not lost
                  and path["held"]>=66 and path["worst"]>=20 and path["reply"]>=23)
            supports=int(a=="equal"and evidence and lost<=2 and not added)
            out["verdict"].append(dict(seed=i,arm=a,voices=q["confirm"],extra=q["new"],old=q["old"],
               voice_errors=q["unsafe"],paths=path["mixing"],lost=lost,repaired=repaired,
               errors=path["unsafe"],introduced=added,worst=path["reply"],absolute=held,
               supports=supports,passed=int(supports and held and q["eligible"])))
    return out


def verify():
    data={k:list(rows(k,"duologue"))for k in RAW}
    for k,v in total(data).items():assert v==list(rows(k,"duologue")),k
    for q in rows("verdict","duologue"):print("DUOLOGUE",*q.values())


if __name__=="__main__":verify()
