"""Redact CUEBOOKR provider records. No device, identity, label, address or credential."""
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from seafold_receipts import get,proof,num,H


def emit():
    assert not sys.flags.optimize
    orders=[]
    billed=[]
    costs=[]
    failures=[]
    fees={}
    for f in sorted((H/"v2revbookbudget").glob("billed*.json")):
        row=report.read(f.relative_to(H))
        index=len(billed)+1
        assert row["active"]==0 and row["leases"]==27+len(row["attempts"])
        assert row["previous"]>=27.151999 and row["current"]<=5
        assert abs(row["previous"]+sum(x["posted"]for x in row["attempts"])-row["posted"])<.000002
        assert abs(row["previous"]+row["older_reserve"]+row["current"]-row["earmarked"])<.000002
        assert row["posted"]<=row["earmarked"]<=160
        assert abs(sum(x["booked"]for x in row["attempts"])-row["current"])<1.e-7
        assert re.fullmatch(r"[0-9T:.+-]{16,40}",row["utc"])
        billed.append(dict(check=index,proof=proof(f),**{k:row[k]for k in
           ("utc","leases","active","posted","earmarked","previous","older_reserve","current")}))
        for x in row["attempts"]:
            assert abs(sum(x["receipts"])-x["posted"])<.000002 and 0<x["posted"]<=x["booked"]
            q=x["attempt"]
            fees[q]=num(x["posted"])
            for j,v in enumerate(x["receipts"],1):
                costs.append(dict(check=index,attempt=q,line=j,amount=num(v),total=fees[q],held=num(x["booked"])))
    for k in range(1,8):
        p=H/("v2workspacerevbook"+str(k))
        if not(p/"order.json").is_file():continue
        item=get(p/"order.json")
        quote=item["quote"]
        info=item["header"]
        i=info["seed"]
        assert info["series"]=="revbook" and info["cap"]==5. and info["approved"]and i in (1,2,3)
        assert quote["model"]=="RTX 4090"and item["forecast"]<=1.45 and info["hours"]==1.45
        ticket=H/("v2cuebookrsource"+str(i))/"receipt.json"
        source=report.read(ticket.relative_to(H))
        assert info["study"]==proof(ticket)and info["packet"]==source["parent"]and info["addon"]==source["addon"]
        assert info["format"]==source["return_program"]
        none=(p/"none").exists()
        activated=(p/"binding.json").is_file()
        if not none and not (p/"closed.json").exists():continue
        assert none!=activated
        closed={}
        if activated:
            bind=get(p/"binding.json")
            assert bind["label"]==item["label"] and bind["new"]not in item["prior"]
            closed=get(p/"closed.json")
            assert closed["confirmed"]and get(p/"armed.json")["limit"]==item["end"]
            assert re.fullmatch(r"[0-9T:.+-]{16,40}",closed["at"])
        def found(x):
            q=p/(x+".json")
            return get(q)if q.is_file()else {}
        result=found("result")
        live=found("transfer")
        mark=result.get("proof","")
        if mark:
            assert re.fullmatch(r"[a-f0-9]{64}",mark)
            back=H/("v2cuebookronceballadlarge"+str(i))/"replay.json"
            if back.exists():assert mark==proof(back)
        for path in sorted(p.glob("failure*.json")):
            trial=get(path)
            assert re.fullmatch(r"[a-z0-9_]{1,58}",trial["where"])and re.fullmatch(r"[a-f0-9]{64}",trial["error"])
            failures.append(dict(attempt=k,phase=trial["where"],exit=int(trial["exit"]),
                 wall=num(trial["elapsed"]),error=trial["error"],reference=proof(path)))
        entry=dict(attempt=k,seed=i,issued=int(activated),rate=num(quote["upper"]),
          disk=num(quote["storage"]),gb_in=num(quote["incoming"]),gb_out=num(quote["outgoing"]),
          projection=num(item["forecast"]),seconds_allowed=num(item["end"]-item["began"]),
          packet=source["parent"],extra=source["addon"],sealed=int(bool(mark)),replay=mark,
          closed=closed.get("at",""),confirmed=int(bool(closed)),seconds=num(closed.get("seconds",0)),
          boot=num(found("ready").get("boot",0)),transfer=num(live.get("seconds",0)),
          bytes_in=num(live.get("sent",0)),extra_bytes=num(result.get("additional",0)),
          bytes_out=num(result.get("bytes",0)),reading=num(result.get("returned",0)),
          last_bill=fees.get(k,""),settled=int(k in fees))
        for stage in ("verify","pre","fit","train","smoke","learn","exam","replay"):
            entry["sec_"+stage]=num(result.get("phases",{}).get(stage,{}).get("seconds",0))
        orders.append(entry)
    for k,t in (("orders",orders),("billing",billed),("charges",costs),("failures",failures)):
        if t:report.output("cuebookr_"+k+".csv",t)


if __name__=="__main__":emit()
