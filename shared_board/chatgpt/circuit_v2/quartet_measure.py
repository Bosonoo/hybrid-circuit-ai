"""QUARTET. Examiner-only factor swaps between one writer's earlier and later state."""
from collections import defaultdict

COUNT=16
EVENTS=("pause","aside","change")
FACTORS=("body","bank","recent","return")
RECHECK=(0,11)
BITS=(1,2,4,8)


def splice(before,after,mask):
    """Only bank, recent and the active posterior enter the next owner read."""
    assert mask in range(16) and len(before)==len(after)
    original,live=before[-1],after[-1]
    assert len(original)==len(live)==6
    body=before[:-1] if mask&1 else after[:-1]
    return body+(tuple(a if flag&mask else b for a,b,flag in
               zip(original,live,(2,0,0,8,4,8),strict=True)),)


def grade(text,stop,first,later,ends,item,other,event,eligible):
    # Digits and attached punctuation are errors. The continuation can
    # be well chosen even if its subject was misspelled.
    assert first!=later and event in EVENTS
    name,_,rest=text.partition(" ")
    suffix=" "+rest if _ else ""
    assert all(x.startswith(" ") for x in ends) and len(set(ends))==len(ends)
    new=event=="change"
    goal=later if new else first
    rival=first if new else later
    right=other if new else item
    wrong=item if new else other
    word=int(name==goal)
    action=int(right>=0 and suffix==ends[right])
    obsolete=int(new and item>=0 and text==first+ends[item] and stop)
    rival_verb=int(right!=wrong and wrong>=0 and suffix==ends[wrong])
    proper=int(bool((new or eligible) and word and action and stop))
    return dict(word=word,action=action,rival=int(name==rival),obsolete=obsolete,
        rival_verb=rival_verb,contrast=int(right!=wrong and item>=0),exact=proper,
        capped=int(not stop),both=int(word and action))


def summarize(data):
    all_rows=[]
    units=[]
    effect=[]
    groups=defaultdict(dict)
    for ix,x in enumerate(data):
        for mode in EVENTS:
            z=x["events"][mode]
            safe=int(z["route"]==2)
            live=x["accepted"]*safe
            for m,turn in enumerate(z["rows"]):
                assert turn["mask"]==m and m not in groups[mode,ix]
                g=turn["grade"]
                exact=live*g["exact"]
                choice=turn["chosen"]
                row=dict(j=ix,event=mode,mask=m,safe=safe,valid=live,raw=exact,
                    write=int(choice==0),chat=int(choice==1),wait=int(choice==2),
                    files=int(choice==3),delivered=exact*int(choice==0),
                    selected_old=live*g["obsolete"]*int(choice==0),
                    miss_word=live*(1-g["word"]),miss_action=live*(1-g["action"]),
                    opposite=live*g["rival"],other_act=live*g["rival_verb"],**g)
                groups[mode,ix][m]=row
                all_rows.append(row)
            assert len(groups[mode,ix])==16
    if len(data)!=COUNT:
        return dict(cases=all_rows)
    for mode in EVENTS:
        copies=[groups[mode,i] for i in range(COUNT)]
        totals=[]
        for m in range(16):
            contrasts=[(d[m],d[0]) for d in copies]
            wins=sum(a["raw"]*(1-b["raw"]) for a,b in contrasts)
            loss=sum((1-a["raw"])*b["raw"] for a,b in contrasts)
            sent_lost=sum((1-a["delivered"])*b["delivered"] for a,b in contrasts)
            agg={k:sum(d[m][k] for d in copies) for k in copies[0][m] if k not in ("j","event","mask")}
            assert agg["write"]+agg["wait"]+agg["chat"]+agg["files"]==COUNT
            assert agg["raw"]-sum(d[0]["raw"] for d in copies)==wins-loss
            totals.append(dict(event=mode,mask=m,n=COUNT,gain=wins-loss,repaired=wins,
                                    lost=loss,delivered_lost=sent_lost,**agg))
        for r in totals:
            r["gap"]=totals[15]["raw"]-r["raw"]
            r["enough"]=int(mode=="aside" and r["gain"]>=6 and r["gap"]<=2)
        units.extend(totals)
        for name,bit in zip(FACTORS,BITS,strict=True):
            edges=[(d[m|bit],d[m]) for d in copies for m in range(16) if not (m&bit)]
            gain=sum(a["raw"]-b["raw"] for a,b in edges)
            loss=totals[15]["raw"]-totals[15-bit]["raw"]
            effect.append(dict(event=mode,factor=name,n=COUNT,pairs=len(edges),single=totals[bit]["gain"],
                 all_but=loss,needed=int(mode=="aside" and loss>=4),
                 net=gain,average=gain/8,
                 repaired=sum(a["raw"]*(1-b["raw"]) for a,b in edges),
                 spoiled=sum(b["raw"]*(1-a["raw"]) for a,b in edges)))
    def find(mode,m):
        return units[16*EVENTS.index(mode)+m]
    def excess(b):
        return int(2*b["miss_word"]>b["valid"]-b["raw"])
    summary=[]
    for m in range(16):
        q=find("aside",m)
        c=find("change",m)
        p=find("pause",m)
        summary.append(dict(mask=m,n=COUNT,aside=q["raw"],near=q["gap"],gain=q["gain"],
               valid=q["valid"],selected=q["delivered"],page=q["files"],
               need=q["miss_word"],majority=excess(q),sufficient=q["enough"],
               paused=p["raw"],changed=c["raw"],change_loss=c["lost"],
               lost_act=c["delivered_lost"],old=c["obsolete"],selected_old=c["selected_old"],
               veto=int(c["lost"]>0 or c["delivered_lost"]>0)))
    return dict(cases=all_rows,totals=units,factors=effect,verdict=summary)
