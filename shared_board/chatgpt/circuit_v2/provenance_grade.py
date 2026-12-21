"""Grade full pairs without giving the writer either the event type or answer."""
from collections import defaultdict
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import provenance_cell as cell
from provenance_cases import ROUTES,FRESH,TEST,DRAWS,N,BRANCHES,signature


def measures(items,k):
    n=len(items)
    attempts=sum(z[k+"_read"] for z in items)
    correct=sum(z[k+"_right"] for z in items)
    repairs=sum(z[k+"_right"] and not z["direct"] for z in items)
    spoils=sum(z["direct"] and not z[k+"_right"] for z in items)
    assert sum(z["direct"] for z in items)+repairs-spoils==correct
    return dict(n=n,checks=attempts,right=correct,repairs=repairs,spoils=spoils,
            unnecessary=sum(z[k+"_read"] and z["direct"] for z in items),
            skipped=sum(not z[k+"_read"] and z["advantage"]==1 for z in items),
            follows=sum(z[k+"_read"] and z["follows"] for z in items),
            eligible=sum(z["eligible"] for z in items),valid=sum(z["valid"] for z in items),
            ack=sum(z["ack"] for z in items),prepared=sum(z["prepared"] for z in items),
            changed=sum(z[k+"_read"]!=z["slow_read"] for z in items),
            older=sum(z[k+"_read"]*z["own_old"]+(1-z[k+"_read"])*z["direct_old"] for z in items),
            stale=sum(z["side"]=="commit" and z["eligible"] and
                         z["own_old" if z[k+"_read"] else "direct_old"] for z in items),
            tenths=correct*10-attempts)


def pair(left,right,k):
    a,b=left[k+"_read"],right[k+"_read"]
    l,r=left[k+"_right"],right[k+"_right"]
    return dict(tag=k,both=l*r,proposal=l,change=r,looks=a+b,selective=a*(1-b),
              backward=b*(1-a),both_read=a*b,difference=int(a!=b),correct_pair=l*r,
              forced=int(left["own"] and right["own"]),denied=left["direct"]*right["direct"],
              possible=max(left["direct"],left["own"])*max(right["direct"],right["own"]),
              needs_separate=int(left["advantage"]*right["advantage"]==-1),
              best_attained=int(l==max(left["direct"],left["own"]) and
                                r==max(right["direct"],right["own"])),
              needs_slow=int(left["advantage"]==1 and right["advantage"]==-1),
              actually_separate=int(l and r and left["advantage"]*right["advantage"]==-1),
              prefer=int(left[k+"_voltage"]>right[k+"_voltage"]),
              sources=signature([left["proof"],right["proof"]]))


def judge(summary):
    """A win on the fixed primary frame does not amount to a full task pass."""
    def total(k):
        return summary["all",k]
    slow=total("slow")
    before=summary["commit","direct"]
    after=summary["commit","slow"]
    direct=total("direct")
    target=total("short")
    none=total("own")
    assert slow["n"]==96
    success=(slow["both"]>=max(direct["both"],target["both"])+3 and
             slow["tenths"]>max(direct["tenths"],none["tenths"]) and
             slow["both"]>=total("swap")["both"]+2 and
             after["right"]>=before["right"] and after["spoils"]<=1)
    help_page=slow["repairs"]>=3 and slow["follows"]>=2
    full=slow["both"]>=36 and after["spoils"]==0
    return dict(both=slow["both"],direct=direct["both"],refit=target["both"],always=none["both"],
           swap=total("swap")["both"],current=total("current")["both"],former=total("former")["both"],
           flipped=total("flipped")["both"],certainty=total("certainty")["both"],checks=slow["checks"],
           repairs=slow["repairs"],spoiled=slow["spoils"],grounded=slow["follows"],net=slow["tenths"],
           edited=after["right"],stale=after["stale"],spoiled_edit=after["spoils"],
           forced_stale=summary["commit","own"]["stale"],forced_spoiled=summary["commit","own"]["spoils"],
           bound=slow["possible"],needed=slow["needs_separate"],separated=slow["actually_separate"],
           narrow=int(success),page=int(help_page),level=int(full))


def grade(held,weights,old):
    assert len(held)==len(FRESH)*len(DRAWS)*len(TEST)*len(BRANCHES)*N
    data={key:(x,z) for key,x,z in held}
    assert len(data)==len(held)
    table=defaultdict(list)
    decisions=[]
    for frame in TEST:
        batch=[]
        paired=[]
        for p in FRESH:
            for d in DRAWS:
                features=[]
                for side in BRANCHES:
                    features.append(torch.tensor([data[p,d,frame,side,j][0] for j in range(N)],
                                                  dtype=torch.float64))
                rows=[]
                for where,side in enumerate(BRANCHES):
                    scores=cell.compute(features[where],weights,old,features[1-where])
                    turns=[]
                    for j in range(N):
                        x,z=data[p,d,frame,side,j]
                        assert z["actual"]==float(scores["slow"][j])
                        row=dict(panel=p,draw=d,frame=frame,j=j,side=side,**z,
                               **dict(zip(cell.FEATURES,x[:cell.BASE],strict=True)))
                        for k in ROUTES:
                            value=float(scores[k][j])
                            row[k+"_voltage"]=value
                            row[k+"_read"]=int(value>0.)
                            row[k+"_right"]=z["own" if value>0 else "direct"]
                        turns.append(row)
                        batch.append(row)
                    rows.append(turns)
                for j,(left,right) in enumerate(zip(*rows,strict=True)):
                    for part in ("began","edit","light","twin"):
                        assert left[part]==right[part]
                    for k in ROUTES:
                        paired.append(dict(panel=p,draw=d,frame=frame,j=j,**pair(left,right,k)))
        assert len(batch)==96 and len(paired)==48*len(ROUTES)
        table["cases"].extend(batch)
        table["matched"].extend(paired)
        metrics={}
        for k in ROUTES:
            for side in ("all",*BRANCHES):
                trials=batch if side=="all" else [x for x in batch if x["side"]==side]
                row=dict(frame=frame,tag=k,side=side,**measures(trials,k))
                if side=="all":
                    cases=[c for c in paired if c["tag"]==k]
                    for field in ("both","selective","backward","difference","possible","needs_separate",
                                  "needs_slow","actually_separate","prefer","best_attained"):
                        row[field]=sum(c[field] for c in cases)
                metrics[side,k]=row
                table["outcomes"].append(row)
        decisions.append(dict(frame=frame,**judge(metrics)))
    table["frames"]=decisions
    reference,main,ordering,extra=decisions
    gate=dict(primary=main["narrow"],useful=main["page"],joint=main["narrow"]*main["page"],
              benchmark=int(reference["both"]>reference["refit"] and
                     reference["spoiled_edit"]<reference["forced_spoiled"]),
              stable=int(all(x["level"] for x in decisions)),primary_pairs=main["both"],
              primary_denied=main["direct"],order_pairs=ordering["both"],after_delay=extra["both"])
    return dict(table),gate
