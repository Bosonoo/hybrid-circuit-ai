"""Check that the complete start-one records include the interrupted prefix.

This closes the three originally fitted conditions. Other conditions, if added,
do not belong to this reconciliation.
"""
from pathlib import Path
from collections import Counter
import csv
import re

ROOT = Path(__file__).resolve().parent / "metrics"


def take(prefix):
    for f in sorted(ROOT.glob(prefix+"_*.csv")):
        with f.open(encoding="utf8", newline="") as inp:
            for row in csv.DictReader(inp):
                if row["seed"]=="1" and row["arm"] in ("balanced","fork","swap"):
                    yield row


def key(row):
    return tuple(row[n] for n in ("panel","j","first","voice","rev","kind"))


def check():
    keep=list(take("barter_visits"))
    assert len(keep)==576
    current={(r["arm"],r["case"]):r for r in keep}
    assert len(current)==len(keep)
    assert all(r["exam"]==r["repeat"] for r in keep)
    earlier=list(take("barterpartial_items"))
    assert Counter(r["arm"] for r in earlier)=={"balanced":192,"fork":179}
    assert len({(r["arm"],r["case"]) for r in earlier})==371
    for r in earlier:
        s=current[r["arm"],r["case"]]
        for a,b in (("model","author"),("state","saved"),("visit","exam"),("ms","ms")):
            assert r[a]==s[b]
    origins={p["arm"]:p for p in take("barter_origin")}
    assert len(origins)==3 and all(x["exam"]==x["repeat"] for x in origins.values())
    answers={a:{} for a in origins}
    for r in take("barter_items"):
        k=key(r)
        assert k not in answers[r["arm"]]
        assert all(re.fullmatch("[a-f0-9]{64}",r[c]) for c in ("request","target","symbol"))
        answers[r["arm"]][k]=r
    assert len(answers["balanced"])==192*7
    assert all(set(u)==set(answers["balanced"]) for u in answers.values())
    different=Counter()
    for k, base in answers["balanced"].items():
        a,b=answers["fork"][k],answers["swap"][k]
        for field in ("request","target"):
            assert base[field]==a[field]==b[field]
        if a["symbol"]!=b["symbol"]:
            different[k[-1],a["ok"],b["ok"]]+=1
    assert different=={("left","0","0"):5, ("right","0","0"):2,
                       ("left","0","1"):1, ("receiver","0","0"):1}
    print("Identical retained visits",len(earlier),"complete exams and replays",len(current))
    print("Independent vs learned exchange, different normalized answer hashes",sum(different.values()))
    for q in sorted(different):
        print(*q,different[q])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
