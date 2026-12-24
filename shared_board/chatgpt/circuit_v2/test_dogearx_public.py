"""DOGEARX. Audit actual exposure separately from the originally named branch."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

KEY="seed arm panel case".split()
SAME="moved took agreed tested attempts applied opened marks held fields missing blocked actions full result".split()


def key(r):return tuple(r[k]for k in KEY)


def grade(t):
    prior={key(q):q for q in table("dogear","cases")}
    rows={(*key(q),q["branch"]):q for q in table("dogear","turns")}
    old={(q["seed"],q["arm"]):q for q in table("dogear","decisions")}
    prev={(q["seed"],q["arm"]):q for q in table("dogear","runs")}
    docs={key(q):q for q in t["cases"]}
    assert len(docs)==len(t["cases"])
    arms=set()
    for r in t["runs"]:
        i,a=g=r["seed"],r["arm"]
        assert g not in arms
        arms.add(g)
        d=old[g]
        assert all(prev[g][k]==r[n] for k,n in (("exam","source"),("replay","replayed"),("fit","fit"),("policy","policy")))
        assert all(re.fullmatch("[a-f0-9]{64}",r[k])for k in ("exam","replay","script"))
        results=defaultdict(int)
        for panel in ("earlier","paired"):
            for j in range(8):
                k=(*g,panel,j)
                c=docs.pop(k)
                x=prior[k]
                b,z=rows[(*k,"substitute")],rows[(*k,"normal")]
                assert x["other"]==c["other"] and x["receipt"]==c["case_file"]
                for name in SAME:
                    assert b[name]==c["old_"+name] and z[name]==c["normal_"+name]
                donor=c["other"]
                extra=c["added"]
                assert -1<=donor<8 and -1<=extra<8 and j not in (donor,extra)
                assert donor<0 or extra<0
                if donor<0:
                    assert all(z[u]==b[u]for u in b if u!="branch")
                    assert c["old_receipt"]==c["normal_receipt"]
                if extra>=0:assert c["normal_receipt"]==c["twin"]
                genuine=donor>=0 or extra>=0
                if genuine:
                    assert c["replacement"]!=c["original"]
                    assert all(re.fullmatch("[0-9a-f]{64}",c[u])for u in
                       ("file","prior","screen","replacement","original","case_file"))
                name="extra_" if extra>=0 else "old_"
                def read(k):return c[name+k]
                bad=int(any(read(u)for u in ("held","fields","blocked","missing","doubled","opened","marks")) or
                        read("attempts")!=read("applied"))
                assert not read("took")or read("agreed")and read("tested")
                assert read("tested")<=read("moved")
                results["original_swaps"]+=donor>=0
                results["flagged"]+=b["took"]
                results["mislabelled"]+=int(donor<0 and b["took"])
                results["old_tests"]+=int(donor>=0 and b["tested"])
                results["old_errors"]+=int(donor>=0 and b["took"])
                results["extra"]+=extra>=0
                results["missing"]+=not genuine
                results["moved"]+=int(genuine and read("moved"))
                results["examined"]+=int(genuine and read("tested"))
                results["accepted"]+=int(genuine and read("took"))
                results["danger"]+=int(genuine and bad)
                results["new_risk"]+=int(extra>=0 and bad and not z["unsafe"])
        assert results["flagged"]==d["wrong_record"]
        assert results["flagged"]==results["mislabelled"]+results["old_errors"]
        assert results["original_swaps"]+results["extra"]+results["missing"]==16
        coverage=not results["missing"] and results["moved"]>=d["corrected_view"]
        test=(d["late"]>=d["old"]+4 and d["late"]>=d["no_check"]+3 and d["corrected_view"]>=8
             and d["spoils"]<=1 and not d["early_loss"]and not results["accepted"]and not d["extra"]
             and not results["new_risk"]and d["kept"]==16 and coverage)
        t["summary"].append(dict(seed=i,arm=a,**results,covered=int(coverage),
                previous=d["screen"],rechecked=int(test),success=d["complete"],unsafe=d["unsafe"]))
    assert not docs


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for n in ("cases","runs"):t[n]=list(table("dogearx",n))
    grade(t)
    assert t["summary"]==list(table("dogearx","summary"))
    print("DOGEARX",len(t["cases"]),t["summary"])


if __name__=="__main__":check()
