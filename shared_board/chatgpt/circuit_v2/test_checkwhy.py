"""CHECKWHY. Public repeat from the hashed currents and already published paired events."""
from pathlib import Path
from collections import defaultdict
import csv
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import checkwhy as g


def exercise():
    c=0
    for route,a,b,m in itertools.product(range(4),(-1.,0.,1.),(-1.,0.,1.),(.82,.875,.98)):
        z=[0.]*15
        z[:3]=[float(route==t) for t in range(3)] if route<3 else [.34,.33,.33]
        z[3],z[8],z[12],z[13]=a,b,m,1-m
        z[11]=int(a>0 and b<=0)
        z[10]=int(z[11] and m<.875)
        z[14]=int(z[11] and 1-m<.875)
        rc=g.decision(z)
        assert rc["own"]==int(route<2 and z[10]) and rc["signal"]==int(route<2 and a>0)
        assert rc["allow_stale"]>=rc["own"] and rc["allow_match"]>=rc["own"]
        c+=1
    assert g.exchange([])["outcomes"]==1
    assert g.exchange([({"own":1,"benefit":1},{"own":0,"benefit":0})])["at_least"]==1
    print(c,"gate boundary cases")


def public():
    def collect(key):
        for path in sorted((Path(__file__).parent/"metrics").glob(key+".csv")):
            with path.open(encoding="utf-8-sig",newline="") as f:
                yield from csv.DictReader(f)
    def key(row):
        return tuple(row[k] for k in ("actor","seed","j","draw","q","mode"))
    events={key(r):r for r in collect("sequel_events_*")}
    groups=defaultdict(lambda:defaultdict(dict))
    for line in collect("checkwhy_record"):
        e=events[key(line)]
        assert line["proof"]==e["receipt"]
        row={k:int(e[k]) for k in g.MEASURES}
        row.update({k:e[k] for k in ("motion","answer","visible","source","initial","final")})
        # The paired simulator auditor checks exact cursor starts in private receipts.
        row.update(start=None,first=int(line["first"]),available=1,z=[float(line["v%d"%t]) for t in range(15)])
        a,i,j,d,q,m=key(line)
        groups[a,i][int(j),int(d),int(q)][m]=row
    assert groups
    total=0
    refs={(v["actor"],v["seed"],v["panel"],v["method"]):v for v in collect("checkwhy_recount")}
    for (a,i),records in groups.items():
        signals,summary=g.recount(records)
        for entry in summary:
            old=refs[a,i,entry["panel"],entry["method"]]
            assert all(str(v)==old[k] for k,v in entry.items())
            total+=1
    assert total==len(refs)
    print(len(groups),"complete fits",total,"public totals")


if __name__=="__main__":
    exercise()
    if "--public" in sys.argv:
        public()
