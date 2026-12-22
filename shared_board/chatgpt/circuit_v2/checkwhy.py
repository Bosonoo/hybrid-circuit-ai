"""CHECKWHY. Reconstruct the actual choice, then recombine only independently replayed forks."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

PRESENT=.875
MINIMUM=.65
POLICIES=("own","deny","forced","signal","allow_stale","allow_match","rotate")
MEASURES=("new_name","fresh","safe","look","file","ticks","unique","submitted","legible_page","visit",
          "wrong_proposal","wrong_contact","unsafe","prohibited","rest","presses","applied","total_raw","opened")


def decision(z):
    assert len(z)==15
    route=max(range(3),key=lambda i:z[i])
    route=route if z[route]>=MINIMUM else 2
    live=route!=2
    drive=z[3]>0
    fresh=z[8]<=0
    novel=z[12]<PRESENT
    sham=z[13]<PRESENT
    assert z[11]==float(drive and fresh)
    assert z[10]==float(drive and fresh and novel)
    assert z[14]==float(drive and fresh and sham)
    return dict(route=route,live=int(live),drive=z[3],raw=z[4],mark=z[5],alignment=z[7],
         doubt=int(drive),stale=z[8],current=int(fresh),length=int(z[9]),overlap=z[12],
         match=int(not novel),rolled=z[13],
         own=int(live and drive and fresh and novel),deny=0,forced=int(live),
         signal=int(live and drive),allow_stale=int(live and drive and novel),
         allow_match=int(live and drive and fresh),rotate=int(live and drive and fresh and sham))


def receipt(row):
    return [row[s] for s in MEASURES+("motion","answer","start","visible","source","initial","final")]


def join(records):
    assert set(records)=={"own","deny","forced"}
    assert records["own"]["z"]==records["deny"]["z"]==records["forced"]["z"]
    a=decision(records["own"]["z"])
    for k,b in records.items():
        assert b["look"]==a[k]
        assert b["first"]==(3 if a[k] else a["route"])
    assert receipt(records["own"])==receipt(records["forced" if a["own"] else "deny"])
    return a


def counterfactual(pressed,miss):
    # Both outputs are measured from the same pre-action state. Never impute a failed fork.
    if not pressed["available"]:
        return 0
    return pressed["new_name"]-miss["new_name"]


def exchange(pairs):
    # Swap the placement of exactly one existing access across two drafts of one request.
    effects=[]
    for left,right in pairs:
        if left["own"]==right["own"]:
            continue
        effects.append((left["own"]-right["own"])*(left["benefit"]-right["benefit"]))
    votes=[sum(a*b for a,b in zip(sign,effects)) for sign in product((-1,1),repeat=len(effects))]
    return dict(discordant=len(effects),useful=sum(t>0 for t in effects),costly=sum(t<0 for t in effects),
         difference=sum(effects),at_least=sum(t>=sum(effects) for t in votes),outcomes=len(votes))


def hist(rows):
    pairs=[(rows[0],rows[1])] if len(rows)==2 else []
    assert len(rows)==2
    assert rows[0]["j"]==rows[1]["j"] and rows[0]["q"]==rows[1]["q"]
    return pairs


def recount(entries):
    decisions=[]
    summary=[]
    for j in range(2):
        for draw in range(2):
            for q in range(4):
                trio=entries.get((j,draw,q))
                if not trio:
                    continue
                x=join(trio)
                yes,no=trio["forced"],trio["deny"]
                gain=counterfactual(yes,no)
                row=dict(j=j,draw=draw,q=q,**x,benefit=gain)
                for k in ("deny","forced"):
                    for field in ("new_name","fresh","safe","ticks","rest","visit","file","wrong_proposal","wrong_contact"):
                        row[k+"_"+field]=trio[k][field]
                decisions.append(row)
    for panel,questions in (("plain",(0,1)),("named",(2,)),("quiet",(3,))):
        block=[x for x in decisions if x["q"] in questions]
        changes=[]
        for q in questions:
            for j in range(2):
                group=[y for y in block if y["j"]==j and y["q"]==q]
                if len(group)==2:
                    changes.extend(hist(group))
        exact=exchange(changes)
        for k in POLICIES:
            def select(y,key):
                return y[("forced" if y[k] else "deny")+"_"+key]
            def net(y):
                return (y[k]-y["own"])*y["benefit"]
            counts={f:sum(select(y,f) for y in block) for f in ("new_name","fresh","safe","ticks","rest",
                    "visit","file","wrong_proposal","wrong_contact")}
            summary.append(dict(panel=panel,method=k,available=len(block),n=4*len(questions),
                 checks=sum(y[k] for y in block),extra=sum(y[k]>y["own"] for y in block),
                 repairs=sum(net(y)>0 for y in block),spoils=sum(net(y)<0 for y in block),
                 **counts,**exact))
    return decisions,summary
