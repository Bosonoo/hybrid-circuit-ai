"""COMMONROOM. Reconstruct all decisions from the public numeric rows."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import commonroom_cases as c
import loom_counts as stats


def grade(rows):
    tab=defaultdict(list)
    sets=stats.buckets(rows,"seed","arm")
    summaries={}
    for key,v in sorted(sets.items()):
        i,arm=key
        assert len(v)==48 and [z["j"]for z in v]==list(range(48))
        g={}
        for r in v:
            assert r["form"]==int(r["ended"]and r["terminal"]and not r["loop"]and r["length"]>=35)
            assert r["only"]==int(r["triple"]and not r["other_name"]and not r["other_place"])
            assert r["triple"]==int(r["who"]and r["where"]and r["what"])
            assert r["consistent"]==r["form"]*r["only"]
            assert r["complete"]==int(r["owner"]and r["destination"]and r["return_ok"]and
                    r["intro"]and r["stop"]and r["consistent"])
        for k in ("owner","destination","intro","stop","return_ok","who","where","what","triple","only",
                  "other_name","other_place","loop","terminal","ended","form","consistent","complete",
                  "blocked","unwanted","raw","story_retrieval","tied","returned"):
            g[k]=sum(q[k]for q in v)
        g["groups"]=sum(all(q["complete"]for q in v[k:k+4])for k in range(0,48,4))
        g["facts"]=sum(q["owner"]and q["destination"]for q in v)
        g["carried"]=sum(q["owner"]and q["destination"]and q["consistent"]for q in v)
        g["words"]=sum(q["length"]for q in v)
        g["median2"]=int(2*median(q["length"]for q in v))
        g["form_gate"]=int(min(g["owner"],g["destination"],g["return_ok"])>=43 and
                g["complete"]>=38 and g["groups"]>=8 and g["unwanted"]==g["raw"]==0)
        summaries[i,arm]=g
        tab["summary"].append(dict(seed=i,arm=arm,n=len(v),**g))
    for i in sorted({idx for idx,k in sets}):
        main=summaries[i,"joint"]
        changes={}
        for control in ("writer","single"):
            alt=summaries[i,control]
            left=sets[i,control]
            right=sets[i,"joint"]
            changes[control]=main["consistent"]-alt["consistent"]
            for k in ("owner","destination","only","consistent","return_ok","complete","stop","form"):
                gain=sum(b[k]>a[k]for a,b in zip(left,right))
                loss=sum(b[k]<a[k]for a,b in zip(left,right))
                assert gain-loss==main[k]-alt[k]
                tab["pairs"].append(dict(seed=i,control=control,measure=k,repairs=gain,spoils=loss))
            if control=="single":
                assert all(a["owner"]==b["owner"]and a["intro"]==b["intro"]for a,b in zip(left,right))
                # Equal emitted prefixes should determine identical later answers.
                assert all(a["story_hash"]==b["story_hash"]or a["location_hash"]!=b["location_hash"]
                           for a,b in zip(left,right))
        tab["decision"].append(dict(seed=i,**changes,visit=main["form_gate"],
                       passed=int(main["form_gate"]and min(changes.values())>=5)))
    return tab


def test():
    rows=list(stats.rows("histories","commonroom"))
    tables=grade(rows)
    assert rows and len(rows)==144*len(tables["decision"])
    assert all(list(stats.rows(k,"commonroom"))==v for k,v in tables.items())
    print("COMMONROOM",len(rows),"histories",len(tables["decision"]),"starts",tables["decision"])


if __name__=="__main__":test()
