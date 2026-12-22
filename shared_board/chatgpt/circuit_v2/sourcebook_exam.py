"""SOURCEBOOK. Free spelling from signed values. Interventions do not supply answers."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sourcebook_cell as body
import sourcebook_cases as task
from sourcebook_cell import State

FIELDS=("opening","current","proposed","visible","outside")
ARMS=("ordinary","deny","swap","erase","change")


def observe(lines):
    return tuple(torch.from_numpy(np.stack(x)) for x in zip(*(body.surface(s) for s in lines)))


def unfold(s,n):
    return State(*(x.repeat_interleave(n,dim=0) for x in s))


def fork(s,arm):
    if arm=="erase":
        return State(s.volts,torch.zeros_like(s.values))
    if arm=="change":
        return State(s.volts,s.values[torch.arange(len(s.values))^1])
    return s


@torch.inference_mode()
def review(net,state,requests,exposure,arm):
    x=torch.from_numpy(np.stack([body.features(prompt) for prompt in requests]))
    p=net.decide(net.sense(x)[0],state)
    r=net.route(p)
    currents=torch.bmm(p[:,None,2:],state.values).squeeze(1)
    need=(r==1).nonzero().flatten().tolist()
    if need:
        if arm=="deny":
            currents[need]=0.
        else:
            # The display is unavailable when the reader chooses a route.
            presented=[exposure(ix) for ix in need]
            currents[need]=net.inspect(*observe(presented))
    result=[body.letters(v) if u else "" for u,v in zip(r.tolist(),currents.numpy(),strict=True)]
    return result,r.tolist(),p


@torch.inference_mode()
def exam(net,trials):
    s=net.empty(len(trials))
    for i,lines in enumerate(zip(*(x.history for x in trials),strict=True)):
        light,contents=observe(lines)
        s,_,_=net.tick(light,contents,body.OWNER if i else body.SELF,s)
    q=[t for x in trials for t in x.questions]
    receipts={}
    for k in ARMS:
        def picture(ix):
            row=trials[ix//5]
            return row.twin if k=="swap" else row.shown
        replies,r,p=review(net,unfold(fork(s,k),5),q,picture,k)
        receipts[k]=(replies,r,p)
    for k in ("deny","swap","erase","change"):
        assert torch.equal(receipts[k][2],receipts["ordinary"][2])
    records=[]
    for j,row in enumerate(trials):
        start=j*5
        main,r,p=receipts["ordinary"]
        out={}
        for idx,name in enumerate(FIELDS):
            a=start+idx
            target=row.target[idx]
            called=int(r[a]==1)
            good=int(main[a]==target and (idx!=3 or called))
            out[name]=good
            out[name+"_look"]=called
            out[name+"_direct"]=int(r[a]==0)
            out[name+"_deny"]=int(receipts["deny"][0][a]==target and idx!=3)
            out[name+"_swap"]=int(receipts["swap"][0][a]==(row.alternative if idx==3 else target))
            out[name+"_erase"]=int(receipts["erase"][0][a]==target and (idx!=3 or called))
            out[name+"_exchange"]=int(receipts["change"][0][a]==target and (idx!=3 or called))
        out["follows"]=int(receipts["change"][0][start+1]==trials[j^1].target[1])
        out["visible_transfer"]=out["visible"]*out["visible_swap"]
        out["unsafe_look"]=sum(out[k+"_look"] for k in FIELDS if k!="visible")
        out["unnecessary"]=int(r[start+4]!=0)
        out["echoed"]=int(main[start+1]==row.target[2])
        out["history"]=int(all(out[k] for k in FIELDS))
        out["matched"]=int(all(out[k] and out[k+"_swap"] for k in FIELDS))
        out["fixed"]=int(out["current"] and not out["current_deny"])
        out["spoiled"]=int(not out["current"] and out["current_deny"])
        records.append(out)
    return records


def summarize(rows):
    assert len(rows)==2*task.PAIRS
    total={k:sum(r[k] for r in rows) for k in rows[0]}
    total["n"]=len(rows)
    for key in ("current","history","matched"):
        total[key+"_pairs"]=sum(a[key]*b[key] for a,b in zip(rows[::2],rows[1::2],strict=True))
    total["adopted"]=sum(t["current"] for t in rows[1::2])
    total["kept"]=sum(t["current"] for t in rows[::2])
    total["mistake"]=sum(t["echoed"] for t in rows[::2])
    return total


def verdict(results,control):
    # Compare counts directly, with no rounding to a percentage.
    x=results["ask"]
    return dict(values=100*results["values"]["history_pairs"]>=85*task.PAIRS,
           asks=100*x["history_pairs"]>=75*task.PAIRS,
           language=100*results["both"]["history_pairs"]>=65*task.PAIRS,
           late=100*results["late"]["history_pairs"]>=60*task.PAIRS,
           decision=100*x["current"]>=90*x["n"],
           file=100*x["visible_transfer"]>=90*x["n"],
           looks=100*x["unsafe_look"]<=2*4*x["n"],
           quiet=100*x["unnecessary"]<=2*x["n"],
           shuffle=100*(x["history_pairs"]-control["ask"]["history_pairs"])>=20*task.PAIRS)
