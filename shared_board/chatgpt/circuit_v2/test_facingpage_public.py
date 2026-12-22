"""Independent public verification of FACINGPAGE including all negative controls.

Only Python standard library and the aggregate, per-branch and per-pair CSVs.
"""
import csv
import argparse
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"metrics"


def table(label):
    paths=sorted(ROOT.glob("facingpage_"+label+"_*.csv"))
    for j,p in enumerate(paths,1):
        assert p.stem.endswith("_%02d"%j)
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def identity(x):
    return x["writer"],int(x["seed"])


def row(x):
    return identity(x)+(x["panel"],x["kind"],int(x["j"]),int(x["draw"]))


def unique(items,key):
    out={}
    for item in items:
        i=key(item)
        assert i not in out,i
        out[i]=item
    return out


def audit():
    setups=unique(table("settings"),identity)
    histories=unique(table("histories"),row)
    labels=unique(table("answers"),lambda t:row(t)+(t["mode"],))
    totals=unique(table("summary"),lambda t:identity(t)+(t["kind"],t["mode"]))
    pairs=unique(table("pairs"),lambda t:identity(t)+(t["panel"],t["kind"],int(t["j"]),t["mode"]))
    decisions=unique(table("decision"),lambda t:identity(t)+(t["kind"],))
    controls="direct sweep scramble opening twist release opposite blank choice confidence wording random denied redirect".split()
    assert len(labels)==len(histories)*len(controls)
    complete=0
    for who,cfg in setups.items():
        assert int(cfg["repeated"])<=int(cfg["completed"])
        for sample,z in histories.items():
            if sample[:2]!=who:
                continue
            def answer(k):
                return labels[sample+(k,)]
            assert all(int(answer(k)["eligible"])==int(z["eligible"]) for k in controls)
            assert answer("direct")["opaque"]==answer("blank")["opaque"]==answer("denied")["opaque"]
            for mode in ("choice","confidence","wording","random","redirect"):
                use="choice" if mode=="redirect" else mode
                assert int(z[use])==int(float(z["gate_"+use])>0)
                expected=("opposite" if mode=="redirect" else "sweep") if int(z[use]) else "direct"
                assert answer(mode)["opaque"]==answer(expected)["opaque"]
        if not int(cfg["completed"]):
            continue
        complete+=1
        assert sum(1 for r in histories if r[:2]==who)==240
        for kind in ("two","three","name","object","job"):
            for mode in controls:
                c=Counter()
                for panel in ("return","single"):
                    for j in range(12):
                        tag=who+(panel,kind,j)
                        q=[histories[tag+(d,)] for d in (0,1)]
                        assert q[0]["ask"]==q[1]["ask"] and q[0]["eligible"]==q[1]["eligible"]
                        valid=int(q[0]["eligible"])
                        pair=pairs[tag+(mode,)]
                        assert int(pair["valid"])==valid
                        exact=1
                        direct=1
                        donor=1
                        for d in (0,1):
                            rec=labels[tag+(d,mode)]
                            hit=int(rec["hit"])
                            orig=int(labels[tag+(d,"direct")]["hit"])
                            assert not hit or int(rec["equal"]) and int(rec["end"])
                            exact*=hit
                            direct*=orig
                            donor*=int(labels[tag+(d,"redirect")]["peer"])
                            if valid:
                                c.update(n=1,hit=hit,repair=hit*(1-orig),spoil=orig*(1-hit))
                        assert int(pair["pair"])==exact and int(pair["both_follow"])==exact*donor
                        assert int(pair["won"])==exact*(1-direct) and int(pair["lost"])==direct*(1-exact)
                        if valid:
                            c.update(eligible=1,pair=exact,both_follow=exact*donor)
                t=totals[who+(kind,mode)]
                assert all(int(t[name])==c[name] for name in ("n","hit","repair","spoil","eligible","pair","both_follow"))
            if kind in ("two","three"):
                def n(m,label="pair"):
                    return int(totals[who+(kind,m)][label])
                u=decisions[who+(kind,)]
                chosen=n("choice")
                size=n("choice","eligible")
                lost=max(int(totals[who+(k,"choice")]["spoil"]) for k in ("name","object","job"))
                passed=(size>=8 and chosen>=8 and 5*chosen>=3*size and chosen>=n("direct")+6 and
                        chosen>=max(n("opening"),n("scramble"))+4 and
                        2*n("choice","both_follow")>=chosen and lost<=2)
                forced=(size>=8 and n("sweep")>=n("direct")+6 and 2*n("sweep")>=size)
                assert int(u["passed"])==int(passed) and int(u["access"])==int(forced)
                print(*who,kind,"available",size,"voluntary",chosen,"forced",n("sweep"),
                      "both switch",n("choice","both_follow"),"passed",int(passed),"replayed",cfg["repeated"])
    assert len(decisions)==2*complete and len(totals)==70*complete and len(pairs)==1680*complete
    assert all(key[:2] in setups for key in histories)
    print("FACINGPAGE",len(setups),"settings",complete,"complete",len(histories),"history questions",len(labels),"branches")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--public",action="store_true",required=True)
    cli.parse_args()
    assert __debug__ and ROOT.is_dir()
    audit()
