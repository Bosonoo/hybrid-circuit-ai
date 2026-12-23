"""SEAFOLD private launcher receipts into redacted attempts and replay evidence.

Each attempt number is a local chronological ordinal, unrelated to cloud IDs.
Private account rows never go through report.read or a publication manifest.
"""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import json
import sys
import re
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report

H=report.DATA.resolve()


def get(p):
    return json.loads(p.read_bytes())


def proof(p):
    return sha256(p.read_bytes()).hexdigest()


def num(x):
    y=float(x)
    assert math.isfinite(y) and 0<=y<10**11
    return round(y,9)


def emit():
    assert not sys.flags.optimize
    receipts=[]
    totals=[]
    detail=[]
    evidence=[]
    checks=[]
    failed=[]
    for file in sorted((H/"v2seafoldbudget").glob("billed*.json")):
        data=report.read(file.relative_to(H))
        assert data["active"]==0 and data["leases"]==11+len(data["attempts"])
        assert data["older_reserve"]==1.077 and data["previous"]>25
        assert abs(data["previous"]+sum(q["posted"]for q in data["attempts"])-data["posted"])<1e-6
        assert abs(data["previous"]+1.077+sum(q["booked"]for q in data["attempts"])-data["earmarked"])<1e-6
        assert data["posted"]<=data["earmarked"]<160.
        for t in data["attempts"]:
            assert t["posted"]>0 and abs(t["posted"]-sum(t["receipts"]))<1e-6
            for j,v in enumerate(t["receipts"]):
                detail.append(dict(observed=data["utc"],attempt=int(t["attempt"]),entry=j,charge=num(v)))
        totals.append({**{k:v for k,v in data.items()if k!="attempts"}, "proof":proof(file)})
    if totals:
        report.output("seafold_billing.csv",totals)
        report.output("seafold_charges.csv",detail)
    for n in range(1,15):
        p=H/("v2workspaceseafold%d"%n)
        if not (p/"order.json").is_file():continue
        order=get(p/"order.json")
        quote=order["quote"]
        assert quote["model"]=="RTX 4090" and order["header"]["cap"]==3
        if (p/"none").is_file():
            assert not (p/"binding.json").exists()
            failed.append(dict(attempt=n,phase="no_order",exit=-1,duration=0))
            continue
        if not (p/"closed.json").exists():continue
        closed=get(p/"closed.json")
        assert closed["confirmed"] and closed["seconds"]>0 and (p/"armed.json").is_file()
        bind=get(p/"binding.json")
        assert bind["label"]==order["label"]and bind["new"]not in order["prior"]
        ready=get(p/"ready.json")if (p/"ready.json").exists()else {}
        transfer=get(p/"transfer.json")if (p/"transfer.json").exists()else {}
        header=order["header"]
        assert not transfer or transfer["packet"]==header["packet"]
        info=dict(attempt=n,rate=num(quote["upper"]),storage=num(quote["storage"]),
            gb_in=num(quote["incoming"]),gb_out=num(quote["outgoing"]),
            planned_hours=num(header["hours"]),forecast=num(order["forecast"]),
            cutoff=num(order["end"]-order["began"]),approved=int(header["approved"]),
            packet=header["packet"],boot=num(ready.get("boot",0)),runtime=num(transfer.get("runtime",0)),
            transfer=num(transfer.get("seconds",transfer.get("transmit",0))),
            sent=num(transfer.get("sent",transfer.get("bytes",0))),
            closed=closed["at"],elapsed=num(closed["seconds"]),confirmed=int(closed["confirmed"]),
            initial=num(get(p/"bill.json")["total"])if (p/"bill.json").exists()else 0.)
        assert re.fullmatch("[a-f0-9]{64}",info["packet"])
        assert re.fullmatch("[0-9T:.+-]{16,40}",info["closed"])
        for source in sorted(p.glob("failure*.json")):
            record=get(source)
            ident=record["where"]
            assert re.fullmatch("[a-z0-9_]{1,58}",ident)and re.fullmatch("[a-f0-9]{64}",record["error"])
            failed.append(dict(attempt=n,phase=ident,exit=int(record["exit"]),duration=num(record["elapsed"]),
                error_digest=record["error"],reference=proof(source)))
        if n in (3,4,12):
            failed.append(dict(attempt=n,phase="local_headroom" if n!=4 else "readiness",
                               exit=-1,duration=num(closed["seconds"])))
        for stage,arm in header["planned"]:
            assert stage in ("timing","course") and arm in ("aligned","shuffled","frozen")
            key=stage+"_"+arm
            m=p/(key+".json")
            got=m.exists()or (n==2 and (p/"numerical.json").exists())
            d=get(m)if m.is_file()else {}
            if n==2 and got:
                d.update(proof=sha256(get(p/"numerical.json")["replay.json"].encode()).hexdigest())
            status=dict(attempt=n,stage=stage,arm=arm,sealed=int(got),size=int(d.get("bytes",0)),
                proof=d.get("proof",""),returned=num(d.get("returned",0)),elapsed=num(d.get("seconds",0)))
            assert (got and re.fullmatch("[0-9a-f]{64}",status["proof"]))or(not got and not status["proof"])
            for step in ("pre","fit","exam","replay"):
                status[step]=num(d.get("parts",{}).get(step,{}).get("seconds",0))
            evidence.append(status)
            for direction in ("forward","reverse"):
                q=p/(key+"_audit_"+direction+".json")
                if not q.is_file():continue
                review=get(q)
                data=review["rows"]
                assert len(data)==19 and [v[0]for v in data[:-1]]==list(range(18))
                assert review["total"]==[sum(v)for v in zip(*(r[1:]for r in data[:-1]))]+data[-1]
                if got:assert sum(review["total"])==0
                for j,r in enumerate(data[:-1]):
                    checks.append(dict(attempt=n,arm=arm,direction=direction,panel=j,
                        seconds=num(review["seconds"]),proof=proof(q),
                        **dict(zip("account start end ids bad clock steps".split(),r[1:]+data[-1],strict=True))))
        receipts.append(info)
    for k,t in (("attempts",receipts),("deliveries",evidence),("failures",failed),("audits",checks)):
        if t:report.output("seafold_"+k+".csv",t)


if __name__=="__main__":emit()
