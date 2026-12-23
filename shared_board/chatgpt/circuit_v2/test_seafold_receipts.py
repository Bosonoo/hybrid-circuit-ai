"""Reconcile SEAFOLD receipts and exact replay status without account access."""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

METRICS=Path(__file__).resolve().parent/"metrics"


def rows(table):
    with (METRICS/("seafold_"+table+".csv")).open(encoding="utf8",newline="")as f:
        data=list(csv.DictReader(f))
    assert data
    return data


def digest(s):
    assert re.fullmatch("[a-f0-9]{64}",s)


def check():
    assert not sys.flags.optimize
    attempts=rows("attempts")
    rates={int(x["attempt"]):x for x in attempts}
    assert len(rates)==len(attempts)
    for n,a in rates.items():
        digest(a["packet"])
        assert int(a["confirmed"]) and int(a["approved"])==int(n>=3)
        assert 0<float(a["elapsed"])<float(a["cutoff"])+120
        assert 0<float(a["storage"])<float(a["rate"])<=.53
        assert 0<=float(a["transfer"])<float(a["elapsed"])
        assert float(a["sent"])in (0,217948160 if n>=3 else 8089600)
        raw=1.25*(float(a["rate"])*(float(a["planned_hours"])+.2)+12*float(a["gb_in"])+float(a["gb_out"]))
        assert abs(raw-float(a["forecast"]))<3.e-6
    failures=rows("failures")
    missing=set()
    for f in failures:
        n=int(f["attempt"])
        if f["phase"]=="no_order":
            assert n not in rates and n not in missing
            missing.add(n)
        else:
            assert n in rates and float(f["duration"])<=float(rates[n]["elapsed"])+1
            if f["error_digest"]:
                digest(f["error_digest"])
                digest(f["reference"])
    assert set(range(1,max(rates.keys()|missing)+1))==rates.keys()|missing
    seen=set()
    prior=[]
    for b in rows("billing"):
        utc=b["utc"]
        digest(b["proof"])
        assert utc not in seen and int(b["active"])==0
        seen.add(utc)
        fees=defaultdict(dict)
        for q in rows("charges"):
            if q["observed"]!=utc:continue
            n=int(q["attempt"])
            j=int(q["entry"])
            assert n in rates and j not in fees[n] and float(q["charge"])>=0
            fees[n][j]=float(q["charge"])
        assert set(fees)=={n for n in rates if rates[n]["closed"]<=utc}
        assert int(b["leases"])==len(fees)+11
        posted=float(b["previous"])
        held=posted+float(b["older_reserve"])
        for n,g in fees.items():
            assert set(g)==set(range(len(g))) and sum(g.values())>0
            posted+=sum(g.values())
            held+=max(float(rates[n]["forecast"]),sum(g.values()))
        assert abs(float(b["posted"])-posted)<1e-6
        assert abs(float(b["earmarked"])-held)<1e-6 and posted<=held<160
        prior.append((utc,posted,held))
    assert seen=={q["observed"]for q in rows("charges")}
    by_key={}
    sealed=set()
    for f in rows("deliveries"):
        n=int(f["attempt"])
        key=n,f["arm"]
        assert n in rates and key not in by_key
        by_key[key]=f
        if int(f["sealed"]):
            digest(f["proof"])
            pair=rates[n]["packet"],f["arm"]
            assert pair not in sealed
            sealed.add(pair)
            if n>2:assert float(f["replay"])>0 and float(f["exam"])>0 and int(f["size"])>0
        else:assert not f["proof"]
    audits=defaultdict(dict)
    for r in rows("audits"):
        k=int(r["attempt"]),r["arm"]
        assert k in by_key
        digest(r["proof"])
        d=r["direction"]
        j=int(r["panel"])
        assert d in ("forward","reverse") and j not in audits[k,d]
        checks=[int(r[f])for f in "account start end ids bad clock steps".split()]
        assert min(checks)>=0 and (not sum(checks)or not int(by_key[k]["sealed"]))
        audits[k,d][j]=checks
    for g in audits.values():
        assert set(g)==set(range(18))
    for k in by_key:
        if k[0]>=7 and int(by_key[k]["sealed"]):
            assert all((k,d)in audits for d in ("forward","reverse"))
    print("contracts",len(rates),"without order",len(missing),"sealed",len(sealed),"latest receipt",max(prior))


if __name__=="__main__":
    check()
