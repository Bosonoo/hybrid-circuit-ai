"""Retrospective first failed turn, with no change to the registered visit gates."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from brocade_cases import pin
from report import output


def failures(study):
    acts=buckets(rows("items",study),"seed","arm","j")
    visits=buckets(rows("visits",study),"seed","arm")
    parts=[]
    table=[]
    for (i,a),v in visits.items():
        assert len(v)==(16 if study=="reed"else 10)
        group=[]
        for h in v:
            j=h["j"]
            x=acts[i,a,j]
            assert [t["k"]for t in x]==list(range(h["tried"]))and h["tried"]<=h["n"]
            bad=[t for t in x if not t["ok"]]
            assert (not bad and len(x)==h["n"])==bool(h["complete"])
            cause=bad[0]["failure"]if bad else "ok"if h["complete"]else "skipped"
            assert cause==h["first"]
            task=bad[0]["name"]if bad else cause
            group.append(dict(study=study,seed=i,arm=a,j=j,panel=h["panel"],target=task,why=cause,
                first=bad[0]["k"]if bad else len(x)if not h["complete"]else -1,
                earlier=bad[0]["k"]if bad else len(x),loss=len(bad),omitted=h["n"]-len(x),
                through=int(h["complete"]),end=h["n"],actual=len(x),record=pin(x)))
        names=("account","amend","pick","holder","place","aside","story","follow","stop","skipped","ok")
        z=Counter(x["target"]for x in group)
        assert not set(z)-set(names)
        parts+=group
        table.append(dict(study=study,seed=i,arm=a,n=len(v),**{k:z[k]for k in names},
            interrupted=sum(g["why"]not in ("ok","author")for g in group),
            other_errors=sum(max(0,g["loss"]-1)for g in group),archive=pin(group)))
    return parts,table


def run(write):
    for s in ("reed","musicdesk"):
        parts,summary=failures(s)
        for key,data in (("first",parts),("causes",summary)):
            if write:output(f"{s}_{key}_001.csv",data)
            assert list(rows(key,s))==data
        for r in summary:
            print(s,r["arm"],r["seed"],{k:v for k,v in r.items()if v and k not in
                ("arm","seed","study","archive","other_errors","n")})


if __name__=="__main__":run("write"in sys.argv)
