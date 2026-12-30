"""Check the signs, totals and inclusion of every recorded intervention.

Static companion to gapwire.py. A full proof regeneration also requires the
synthetic model refits, and cannot be replaced by comparing stored letters.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from itertools import product
import argparse
import csv
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from pairwire import BASE,table
from weighwire_grade import load


def read(label,key):
    with (BASE/f"pairwire_gap_{label}_{key}_001.csv").open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def audit(label,evidence,control):
    old=label=="early"
    start=101 if old else 201+12*(int(label)-1)
    shadow={}
    for r in control:
        i,a,k=int(r['seed']),r['arm'],r['group']
        shadow[i,a,k]=r
    assert len(shadow)==len(control)
    evidence_by_key=defaultdict(dict)
    count=0
    for r in evidence:
        assert r["errors"]==r["unknown"]=="0"
        i,a,k=int(r['seed']),r['arm'],r['group']
        drop=("seed","arm")
        q={z:(v if z in ("votes","group")else int(v))for z,v in r.items() if z not in drop}
        assert 6<=q["n"]<=24 and re.fullmatch("[a-fx]{108}",q["votes"])
        assert 0<=q["slack"]<=12*10**15 and 0<=q["spread"]<=10**21
        key=(q["n"],q["mask"])
        assert key not in evidence_by_key[i,a,k]
        evidence_by_key[i,a,k][key]=q
        count+=1
    groups={"base":"ordinary","switch":"intervention"if old else "timing"}
    if not old:groups["levels"]="profiles"
    expected=set(product(range(start,start+12),("slots","tied"),groups))
    assert set(evidence_by_key)==set(shadow)==expected
    assert len(evidence)==count
    independent={k:load(v,("n","mask"),old)for k,v in groups.items()}
    out=[]
    for k in sorted(groups):
        for a in ("slots","tied"):
            combined=[]
            for i in range(start,start+12):
                q=evidence_by_key[i,a,k]
                c=shadow[i,a,k]
                assert set(independent[k][i,a])==set(q)
                ordered=[q[j]for j in sorted(q)]
                raw=json.dumps(ordered,sort_keys=True,separators=(",",":")).encode("ascii")
                assert sha256(raw).hexdigest()==c["seal"]
                assert int(c["sets"])==len(ordered)
                assert int(c["slack"])==min(t["slack"]for t in ordered)
                assert int(c["spread"])==max(t["spread"]for t in ordered)
                assert int(c["errors"])==int(c["unknown"])==0
                for j,t in q.items():
                    r=independent[k][i,a][j]
                    for d,b in enumerate(("open","first","second")):
                        assert t["votes"][d::3]==r[b]
                    combined.append(t)
            out.append(dict(sample=label,arm=a,group=k,programs=len(combined),
                histories=36*len(combined),decisions=108*len(combined),
                ties=sum(t["votes"].count("x")for t in combined),
                min_slack=min(t["slack"]for t in combined),
                max_spread=max(t["spread"]for t in combined)))
    assert sum(x["programs"]for x in out)==count
    return out


def verify(early=False,write=False):
    allrows=[]
    for label in (["early"]if early else ["early","1","2","3"]):
        allrows+=audit(label,read(label,"programs"),read(label,"summary"))
    if not early:table("gap_totals",allrows,write)
    print("Programs",sum(t["programs"]for t in allrows),
          "decisions",sum(t["decisions"]for t in allrows),
          "ties",sum(t["ties"]for t in allrows),
          "min slack E-15",min(t["min_slack"]for t in allrows),
          "max spread E-21",max(t["max_spread"]for t in allrows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--earlier",action="store_true")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    if not __debug__:raise RuntimeError("Enable assertions")
    verify(a.earlier,a.write)
