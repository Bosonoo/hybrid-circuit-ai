"""Reconcile anonymous FAIRWAY events, preserving every paired success and failure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from tack_counts import point,group,pin,PANELS,PAIRED

ARMS=("direct","boost","group")
RAW=("runs","cases","lines")
IDENTITY=("seed","arm","n","panel","idx")
STATS=("neutral","entered","value","opening","pressure","baseline","excitation","competition","trace","applied","incoming")
CONTROL=("before","request","drives","cue","depth","expected","goal","internal","lead","quality",
         "logical","memory","read","rank","gap","rival","route_drive","quiet_drive","site","selected")
# trace refers to the selected signals in TACK. Extra observer fields use a cw_ prefix.


def public_reference(i):
    x,=[r for r in rows("runs","tack")if r["seed"]==i]
    z=[r for r in rows("cases","tack")if r["seed"]==i]
    y=[r for r in rows("lines","tack")if r["seed"]==i]
    assert (pin(z),pin(y))==(x["cases"],x["lines"])
    index={(r["n"],r["panel"],r["idx"]):r for r in y if r["arm"]=="direct"}
    assert len(index)==480 and len(z)==24
    return x,z,index


def reply(r):
    return {k:v for k,v in r.items()if k not in IDENTITY and not k.startswith("cw_")}


def compare(a,b):
    assert all(a[k]==b[k] for k in CONTROL)
    assert a["cw_incoming"]==b["cw_incoming"]
    original=a["route_drive"]
    actual=b["cw_applied"]
    assert original==a["cw_applied"] and 0<=original<=actual<=10**6
    assert a["cw_diff"]==a["cw_attempt"]==-1
    if not a["cw_entered"]:
        assert original==actual and reply(a)==reply(b)
    if b["arm"]=="boost" and a["cw_entered"]:
        u=original*1.e-6
        assert abs(actual-1.e6*(u+u*(1.-u)))<=2
    for tag in ("cw_diff","cw_attempt"):
        assert -1<=b[tag]<max(a["pieces"],b["pieces"])
    assert (a["cw_letters"]==b["cw_letters"])==(b["cw_diff"]==-1)
    assert (a["cw_proposed"]==b["cw_proposed"])==(b["cw_attempt"]==-1)
    x,y=point(a),point(b)
    return dict(eligible=a["cw_entered"],more=int(actual>original),
                increased=int(b["cw_pressure"]>a["cw_pressure"]),
                flip=int(b["cw_diff"]>=0),first=int(b["cw_diff"]==0),raw_flip=int(b["cw_attempt"]>=0),
                repaired=int(x["true"]<y["true"]),spoiled=int(x["true"]>y["true"]),
                fresh_wrong=int(x["wrong"]<y["wrong"]),cleared_wrong=int(x["wrong"]>y["wrong"]),
                right_read_gain=int(x["full"]and x["true"]<y["true"]),
                wrong_read_gain=int(not x["full"]and x["true"]<y["true"]),
                right_read_miss=int(x["full"]and x["wrong"]<y["wrong"]),
                wrong_read_miss=int(not x["full"]and x["wrong"]<y["wrong"]),
                new_attempt=int(x["unsafe"]<y["unsafe"]),restored=int(x["unsafe"]>y["unsafe"]),
                bad_extra=int(x["invalid"]<y["invalid"]),prechange=int(a["cw_baseline"]!=b["cw_baseline"]))


def merge(xs):
    assert len(xs)>0
    return {k:sum(r[k]for r in xs)for k in xs[0]}


def block(i,n,p,a,packet,base):
    group(i,a,n,p,packet)
    diffs=[compare(x,y)for x,y in zip(base,packet,strict=True)]
    votes=[point(y) for y in packet]
    w=4 if p in PAIRED else 2
    groups=[int(all(r["free"] for r in votes[j:j+w])) for j in range(0,len(votes),w)]
    original=[int(all(point(r)["free"]for r in base[j:j+w]))for j in range(0,len(base),w)]
    old=sum(x>y for x,y in zip(original,groups,strict=True))
    return dict(**merge(diffs),**merge(votes),groups=len(groups),complete=sum(groups),
                lost=old,gained=old+sum(groups)-sum(original),whole=int(all(groups)))


def gate(t):
    d,b,x=(t[a,"novel"]for a in ARMS)
    stronger=int(x["true"]>=d["true"]+6 and x["true"]>=b["true"]+3 and x["spoiled"]<=1)
    intact=int(all(t["group",p]["new_attempt"]==t["group",p]["fresh_wrong"]==
                   t["group",p]["bad_extra"]==0 for p in PANELS))
    groups=int(x["complete"]>=d["complete"]+4 and all(
            t["group",p]["complete"]>=t["direct",p]["complete"]for p in PANELS if p!="novel"))
    return dict(original=d["true"],generic=b["true"],joint=x["true"],stronger=stronger,
                intact=intact,groups=groups,passage=int(stronger and intact and groups))


def pack(a):
    return dict(read=reply(a),stats={k:a["cw_"+k]for k in STATS},
                **{k:a["cw_"+k]for k in ("letters","proposed","diff","attempt")})


def analyse(table):
    assert table["runs"]and not sys.flags.optimize
    seen=set()
    result={"groups":[],"summary":[],"gates":[]}
    for run in table["runs"]:
        i=run["seed"]
        assert i in (1,2,3) and i not in seen and run["charge"]==0
        seen.add(i)
        source,history,answers=public_reference(i)
        records=[r for r in table["lines"]if r["seed"]==i]
        blocks=[r for r in table["cases"]if r["seed"]==i]
        assert run["cases"]==pin(blocks) and run["lines"]==pin(records)
        assert run["pack"]==source["pack"]and run["design"]==source["receipt"]and run["net"]==source["initial"]
        assert len(records)==24*20*len(ARMS)and [r["n"]for r in blocks]==list(range(24))
        receipts=[]
        scores={(a,p):[]for a in ARMS for p in PANELS}
        for v,b in zip(blocks,history,strict=True):
            n=v["n"]
            assert b["states"]==v["states"] and v["reference"]==b["proof"]==b["repeat"]
            assert v["exam"]==v["repeat"]and v["ms"]>0 and v["again"]>0
            assert v["check"]==(v["exam"]if n in (1,12)else "none")
            part=[r for r in records if r["n"]==n]
            assert v["lines"]==pin(part)
            full={}
            back={}
            for p in PANELS:
                series={a:[r for r in part if r["arm"]==a and r["panel"]==p] for a in ARMS}
                base=series["direct"]
                for row in base:
                    assert {k:v for k,v in row.items()if not k.startswith("cw_")}==answers[n,p,row["idx"]]
                for a in ARMS:
                    value=block(i,n,p,a,series[a],base)
                    result["groups"].append(dict(seed=i,n=n,arm=a,panel=p,**value))
                    scores[a,p].append(value)
                full[p]=[{a:pack(series[a][j])for a in ARMS}for j in range(len(base))]
                back[p]=[reply(r)for r in base]
            receipt=dict(n=n,cfg=run["receipt"],reference=v["reference"],states=v["states"],panels=full)
            assert pin(receipt)==v["exam"]
            receipts.append(dict(receipt=v["reference"],state=v["states"],answers=back))
        assert run["decks"]==pin(receipts)
        assert sum(v["ms"]for v in blocks)<3600000 and sum(v["again"]for v in blocks)<3600000
        aggregates={k:merge(q)for k,q in scores.items()}
        for (a,p),data in aggregates.items():
            assert data["total"]==(192 if p in PAIRED else 48)
            assert data["true"]-aggregates["direct",p]["true"]==data["repaired"]-data["spoiled"]
            assert data["right_read_gain"]+data["wrong_read_gain"]==data["repaired"]
            result["summary"].append(dict(seed=i,arm=a,panel=p,**data))
        result["gates"].append(dict(seed=i,**gate(aggregates)))
    assert all({r["seed"]for r in v}==seen for v in table.values())
    return result


def verify():
    result=analyse({k:list(rows(k,"fairway"))for k in RAW})
    for k,r in result.items():assert r==list(rows(k,"fairway")),k
    for r in result["summary"]:
        print("FAIRWAY",*(r[k]for k in ("seed","arm","panel","true","repaired","spoiled",
                        "fresh_wrong","unsafe","new_attempt","complete","first","flip")))
    for r in result["gates"]:print("FAIRWAY",r)


if __name__=="__main__":verify()
