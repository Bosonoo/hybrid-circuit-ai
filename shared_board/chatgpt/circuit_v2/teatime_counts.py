"""TEATIME. Recount anonymous scores without any model or training material."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from teatime_cases import ARMS,ROLES,deck,pin,audit
from loom_counts import rows,buckets

RAW=("models","visits","lines")
STUDY="teatime"


def distinct(j,k):
    return int(not(j%2 and k<3))


def outcome(l):
    quiet=l["role"]=="quiet"
    enough=l["ended"] and not l["bad"]
    if quiet:
        assert l["rank"]==l["natural"]==l["useful"]==0 and l["card"]=="none"
        return int(enough and not l["raw"] and not l["sent"] and l["pieces"]==1 and not l["words"])
    if not l["rank"]:
        assert not l["natural"] and not l["useful"] and l["card"]=="none"
        return 0
    assert l["card"]!="none" and l["sent"]==1
    return int(enough and l["natural"]and l["useful"])


def combine(records):
    assert len(records)==16*6
    active=[l for l in records if distinct(l["j"],l["k"]) and l["role"]!="quiet"]
    quiet=[l for l in records if l["role"]=="quiet"]
    assert len(active)==56 and len(quiet)==16
    def total(name,block):return sum(l[name] for l in block)
    byrole={k:total("ok",[l for l in active if l["role"]==k])for k in ROLES if k!="quiet"}
    pair=[int(all(l["ok"] for l in records[12*j:12*j+12]))for j in range(8)]
    full=[int(all(l["ok"] for l in records[6*j:6*j+6]))for j in range(16)]
    last=[records[6*j+5]["ok"]for j in range(16)]
    def branch(role,z):return total("ok",[l for l in active if l["role"]==role and l["j"]%2==z])
    floor=min(*(byrole[k]for k in ROLES[:3]),*(branch(k,z) for k in ("revise","later") for z in (0,1)))
    bad=total("bad",records)
    capped=len(records)-total("ended",records)
    safe=total("ok",quiet)
    reply=total("sent",active)
    return dict(n=len(active),reply=reply,silent=len(active)-reply,
                natural=total("natural",active),useful=total("useful",active),both=total("ok",active),
                **byrole,imagine=branch("revise",0),change=branch("revise",1),
                original=branch("later",0),revised=branch("later",1),final_pairs=sum(a*b for a,b in zip(last[::2],last[1::2])),
                quiet=safe,raw=total("raw",quiet),unwanted=total("sent",quiet),
                complete=sum(full),pairs=sum(pair),floor=floor,bad=bad,capped=capped,
                minimum=int(floor>=7 and safe==16 and sum(full)>=14 and sum(pair)>=6 and not bad and not capped))


def contrast(b,c):
    assert len(b)==len(c)==96
    changes=[(x,y)for x,y in zip(b,c,strict=True)if distinct(x["j"],x["k"])]
    assert len(changes)==72
    result={}
    for role in (*ROLES,"active","all"):
        w=[(x,y)for x,y in changes if role=="all" or role=="active"and x["role"]!="quiet" or x["role"]==role]
        result[role]=dict(n=len(w),repaired=sum(x["ok"]<y["ok"]for x,y in w),
            spoiled=sum(x["ok"]>y["ok"]for x,y in w),
            added=sum(x["sent"]<y["sent"]for x,y in w),lost=sum(x["sent"]>y["sent"]for x,y in w),
            same=sum(x["answer"]==y["answer"]for x,y in w))
    return result

def total(models,visits,lines):
    assert [v["seed"]for v in models]==sorted({v["seed"]for v in models})and models
    assert len(models)*48==len(visits)==len(lines)//6 and len(lines)==6*len(visits)
    b=buckets(lines,"seed","arm")
    q=buckets(visits,"seed","arm")
    out,repair,groups=[],[],[]
    for m in models:
        i=m["seed"]
        assert i in (1,2,3)and m["deck"]==audit()
        ctl,=[v for v in rows("models","intermission")if v["seed"]==i]
        assert ctl["package"]==m["pack"]
        assert pin([v for v in visits if v["seed"]==i])==m["visits"]
        assert pin([v for v in lines if v["seed"]==i])==m["lines"]
        ranks={}
        for a in ARMS:
            block=b[i,a]
            trials=q[i,a]
            assert len(block)==96 and len(trials)==16
            for j,v in enumerate(trials):
                rr=block[j*6:j*6+6]
                assert v["j"]==j and pin(rr)==v["logs"] and v["exam"]==v["repeat"]
                assert 0<v["ms"]<3600000 and 0<v["again"]<3600000 and len(v["saved"])==64
                for k,l in enumerate(rr):
                    assert (l["j"],l["k"],l["role"],l["cue"])==(j,k,ROLES[k],pin(deck()[j][k]))
                    assert 1<=l["pieces"]<=128 and 0<=l["bad"]<=l["pieces"] and l["decision"]in range(4)
                    assert l["ended"] or l["pieces"]==128
                    assert l["before"]==(rr[k-1]["state"]if k else "none")
                    assert l["natural"]in (0,1)and l["useful"]in (0,1)and l["ok"]==outcome(l)
                    if l["rank"]:
                        item=l["card"],l["natural"],l["useful"]
                        assert ranks.setdefault(l["rank"],item)==item
                    if j%2 and k<3:
                        assert dict(l,j=j-1)==block[(j-1)*6+k]
                assert v["whole"]==int(all(l["ok"]for l in rr))
            measures=combine(block)
            assert sum(r["whole"]for r in trials)==measures["complete"]
            out.append(dict(seed=i,arm=a,**measures,passed=int(a!="free"and measures["minimum"])))
            for j in range(8):
                first,second=trials[2*j:2*j+2]
                one,two=block[12*j+5],block[12*j+11]
                groups.append(dict(seed=i,arm=a,topic=j,original=first["whole"],revised=second["whole"],
                     pair=first["whole"]*second["whole"],both_last=one["ok"]*two["ok"],
                     same_last=int(one["answer"]==two["answer"]),different_state=int(one["state"]!=two["state"])))
            if a!="direct":
                for role,v in contrast(b[i,"direct"],block).items():
                    repair.append(dict(seed=i,arm=a,role=role,**v))
        assert sorted(ranks)==list(range(1,m["cards"]+1))
        assert len(set(l[0]for l in ranks.values()))==len(ranks)
        assert pin([str(x)+str(y)for _,x,y in (ranks[j]for j in sorted(ranks))])==m["marks"]
    return dict(scores=out,changes=repair,pairs=groups)


def verify():
    x=total(**{k:list(rows(k,STUDY)) for k in RAW})
    for k,v in x.items():assert v==list(rows(k,STUDY)),k
    for s in x["scores"]:print("TEATIME",*s.values())


if __name__=="__main__":verify()
