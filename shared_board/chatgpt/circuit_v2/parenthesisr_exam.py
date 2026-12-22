"""PARENTHESISR. Full signed spellings. Pass rules are frozen before fitting."""
from collections import defaultdict
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_cell as cell
from parenthesisr_cell import State,task,frozen,body
from parenthesis_cell import marker,observe,record,counts


def outcome(net,x,base,rows):
    m=counts(x)
    stale=torch.tensor([r.target[1]!=r.target[3] for r in rows])
    assert len(stale)==len(x["look"])
    h=x["hit"]
    m.update(both=int((h[:,0]&h[:,1]).sum()),
         stale_look=int((x["look"][:,1]&stale).sum()),
         requested=int(x["look"][:,3].sum()),declines=int((x["raw"][:,4]==0).sum()),
         physical=int((x["raw"][:,3]==1).sum()),state=frozen.identity(base),output=marker(x))
    return m


def compare(data,tags,x,b):
    for q,k in enumerate(frozen.ROLES):
        good=x["hit"][:,q]
        was=b["hit"][:,q]
        checked=x["look"][:,q]
        data["changes"].append(dict(**tags,role=k,right=int(good.sum()),before=int(was.sum()),
             repairs=int((good&~was).sum()),spoiled=int((~good&was).sum()),
             checked=int(checked.sum()),voluntary=int(x["voluntary"][:,q].sum()),
             gained=int((checked&x["visible"][:,q]&~x["direct"][:,q]).sum()),
             lost=int((checked&~x["visible"][:,q]&x["direct"][:,q]).sum())))


def receipt(net,s,lines,data,tags):
    x,v=observe(lines)
    z,a=net.sense(x)
    next_v=net.pulse(z,body.OWNER,s.volts)
    gain=net.rate(z,next_v,s.volts)
    y=net.tick(x,v,body.OWNER,s)[0]
    assert torch.equal(next_v,y.volts)
    eq=torch.bmm(a[:,:body.ROWS],v)
    assert torch.equal(y.values,s.values+gain.unsqueeze(2)*(eq-s.values))
    for j in range(body.ROWS):
        val=gain[:,j]
        initial=net.hold(next_v).sigmoid()[:,j]
        assert ((val>=0)&(val<=initial)).all()
        data["rates"].append(dict(**tags,row=j,n=len(lines),old=float(initial.mean()),
                         gain=float(val.mean()),small=int((val<.01).sum()),high=int((val>.9).sum())))
    return y


def panel(data,net,head,weights,deck,ref,reverse):
    rows=task.held(deck)
    initial=frozen.state(net,rows)
    stamp=frozen.identity(initial)
    z=frozen.sense(net,rows)
    pack=frozen.bundle(net,head,rows)
    direct=record(net,pack,weights,z,initial)
    # Compare the actual words and stop signs before inspecting any effects.
    p,v=frozen.language(net,rows,initial)
    assert torch.equal(p.reshape_as(direct["p"]),direct["p"])
    if net.arm=="frozen" and deck!="clear":
        same,=[r for r in ref["zero"] if r["panel"]==deck]
        assert same["score"]==marker(direct) and same["state"]==stamp
    def assess(s,topic,delay,action,xrows=rows,b=pack,cue=z):
        for erased in (0,1):
            state=State(s.volts,torch.zeros_like(s.values)) if erased else s
            x=record(net,b,weights,cue,state)
            tags=dict(panel=deck,topic=topic,step=delay,commit=action,erased=erased)
            data["conditions"].append(dict(**tags,**outcome(net,x,state,xrows)))
            if action==-1:
                compare(data,tags,x,direct)
            if deck=="clear" and topic=="person" and delay in (1,8,9):
                for j in range(len(rows)):
                    bit=lambda q:sum(int(t)<<k for k,t in enumerate(q.tolist()))
                    data["cases"].append(dict(**tags,j=j,hit=bit(x["hit"][j]),read=bit(x["look"][j]),
                         volunteer=bit(x["voluntary"][j]),direct=bit(x["direct"][j]),
                         prior=bit(direct["hit"][j]) if action==-1 else -1))
            if net.arm=="frozen" and not erased and delay and action==-1 and deck!="clear":
                same,=[r for r in ref["conditions"] if (r["panel"],r["topic"],r["step"],r["arm"])
                                                    ==(deck,topic,delay,"live")]
                assert same["score"]==marker(x)
    assess(initial,"start",0,-1)
    order=lambda arr:arr[::-1] if reverse else arr
    for topic in order(task.PRIMARY):
        s=initial
        for n in range(1,9):
            lines=[task.intervening(deck,j,n,topic) for j in range(len(rows))]
            s=receipt(net,s,lines,data,dict(panel=deck,topic=topic,step=n,commit=-1))
            if n in task.LAGS:
                assess(s,topic,n,-1)
        if deck=="warm":
            continue
        for action in order((0,1)):
            changed=task.late(deck,action)
            final=receipt(net,s,[r.history[-1] for r in changed],data,
                         dict(panel=deck,topic=topic,step=9,commit=action))
            assert [r.questions for r in rows]==[r.questions for r in changed]
            assess(final,topic,9,action,changed,frozen.bundle(net,head,changed),z)
    assert frozen.identity(initial)==stamp


def decision(reports):
    data={(arm,t["panel"],t["topic"],t["step"],t["commit"]):t
            for arm,report in reports.items() for t in report["conditions"] if not t["erased"]}
    def row(arm,topic="person",step=8,deck="clear",action=-1):
        return data[arm,deck,topic,step,action]
    def main(arm):
        return row(arm)["pairs"]
    out=[]
    for arm in task.REPORT:
        short=row(arm,step=1)["pairs"]
        gain=main(arm)-main("frozen")
        earlier=max(row("frozen","start",0,deck)["pairs"]-row(arm,"start",0,deck)["pairs"]
                    for deck in ("warm","same"))
        both=min(row(arm,step=9,action=k)["both"] for k in (0,1))
        offer=min(row(arm,step=9,action=k)["proposal"] for k in (0,1))
        secondary=min(row(arm,t)["pairs"] for t in ("novel","object"))
        stale=max(row(arm,step=n)["stale_look"] for n in task.LAGS)
        basic=(min(short,main(arm))>=112 and gain>=32 and earlier<=4 and min(offer,both)>=224
               and secondary>=96 and stale<=2)
        margin=main(arm)-max(main(m) for m in ("shared","ordinary","exchange"))
        specific=arm=="rows" and basic and margin>=8
        out.append(dict(arm=arm,one=short,eight=main(arm),gain=gain,lost=earlier,both=both,
          proposal=offer,secondary=secondary,stale=stale,margin=margin,passed=int(basic),specific=int(specific)))
    return out


def evaluate(net,head,weights,ref,reverse):
    data=defaultdict(list)
    for deck in task.PANELS[::-1] if reverse else task.PANELS:
        panel(data,net,head,weights,deck,ref,reverse)
    for group in data.values():
        group.sort(key=lambda t:tuple(t.get(k,"") for k in (
                     "panel","topic","step","commit","erased","j","row","role")))
    return dict(data)
