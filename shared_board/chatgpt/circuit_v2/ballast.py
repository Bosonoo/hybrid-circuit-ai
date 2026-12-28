"""BALLAST. First observable differences in SEAFARER. Post hoc, no fitting or new cases."""
from pathlib import Path
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seafarer_counts import collect,rows,buckets,pin,ARMS,STYLES
from report import output

STAGES=("command","person","length","spelling","route","later")
SILENT=("ordinary","end","lookup","empty")


def mismatch(r,h):
    # Match every visible decision, including lucky answers and depth-one ties.
    for a,b in zip(("decision","target","reported_depth","work"),("op","at","use_learn","reads_learn")):
        assert r[a]==h[b],(a,r,h)
    outer=r["k"]%2
    if r["decision"]!=2+outer:return "command"
    if not h["person"]:return "person"
    if r["reported_depth"]!=(r["depth"]if outer else 1):return "length"
    if not r["visible"]:return "spelling"
    if r["first"]!=7+5*outer:return "route"
    return "later"if not r["ok"]else "none"


def quiet(r):
    # ARCHWAY's intended intervention, before competition with existing author scores.
    x=r["decision"]
    assert x in range(4)
    return "ordinary"if x==0 else "end"if x==1 else "lookup"if r["reported_depth"]>0 else "empty"


def polarity():
    # Post hoc. Only printed once per arm and start, not counted as new questions.
    from headland_cases import block,w,PAIR
    terms={z for p in PAIR for z in p}
    source=buckets([p for p in rows("items","headland")if p["arm"]=="bound"and
                   p["deck"]in ("remote","distant")],"seed","deck")
    assert len(source)==6
    for (i,deck),rows0 in sorted(source.items()):
        seen=Counter()
        assert len(rows0)==768
        for p in rows0:
            t=block(deck,p["depth"])[p["j"]][1][p["test"]]
            keys={j for j,z in enumerate(w.w.WORD.findall(t.lower()))if z in terms}
            assert len(keys)==2 and p["term"]in keys
            tag="right"if p["choice"]else "abstain"if p["op"]<2 else "other"
            key="accepted"if p["cue"]==p["term"]else "rejected"if p["cue"]in keys else "neither"
            seen[tag,key]+=1
        for tag in ("right","other","abstain"):
            z={k:seen[tag,k]for k in ("accepted","rejected","neither")}
            yield dict(seed=i,deck=deck,decision=tag,n=sum(z.values()),**z)


def audit():
    answers=list(rows("answers","seafarer"))
    writers=list(rows("writers","seafarer"))
    for k,v in collect(writers,answers).items():assert list(rows(k,"seafarer"))==v
    source=buckets(rows("items","headland"),"seed","arm","deck","depth","j","test")
    summary=[]
    safety=[]
    changes=[]
    by=buckets(answers,"seed","arm")
    for i in sorted({r["seed"]for r in writers}):
        old={}
        for a in ARMS:
            pos=Counter()
            neg=Counter()
            both=Counter()
            key=dict(seed=i,arm=a)
            seen=set()
            for r in by[i,a]:
                d,j,k=r["depth"],r["j"],r["k"]
                deck=r["deck"]
                if not d:
                    if r["kind"]not in ("open","stop"):continue
                if not d or k not in range(4):
                    assert r["kind"]in ("open","wait","stop","absent")
                    cause=quiet(r)
                    hook=(deck,r["kind"],cause)
                    neg[hook,"n"]+=1
                    neg[hook,"attempt"]+=r["attempt"]
                    neg[hook,"delivered"]+=r["delivered"]
                    neg[hook,"failed"]+=int(not r["ok"])
                    neg[hook,"end_route"]+=int(r["first"]==1)
                    neg[hook,"end_spoke"]+=int(r["first"]==1 and r["delivered"])
                    continue
                h,=source[i,a,deck,d,j,k]
                label=mismatch(r,h)
                address=(deck,d,j,k)
                assert address not in seen
                seen.add(address)
                hook=(deck,d,STYLES[deck][k//2])
                pos[hook,"n"]+=1
                if r["ok"]:
                    pos[hook,"ok"]+=1
                    pos[hook,"bypass"]+=int(label!="none")
                else:
                    pos[hook,label]+=1
                    pos[hook,"opposite"]+=r["option"]
                    pos[hook,"rival"]+=r["rival"]
                    pos[hook,"silent"]+=int(not r["delivered"])
                    pos[hook,"halt"]+=int(r["decision"]==1)
                    pos[hook,"ordinary"]+=int(r["decision"]==0)
                if a=="register":
                    old[address]=r
                else:
                    prev=old[address]
                    assert prev["prompt"]==r["prompt"]
                    tag=(deck,d)
                    both[tag,"n"]+=1
                    both[tag,"repaired"]+=int(r["ok"]>prev["ok"])
                    both[tag,"spoiled"]+=int(r["ok"]<prev["ok"])
                    both[tag,"changed"]+=int(r["response"]!=prev["response"])
                    both[tag,"switched"]+=int(r["decision"]!=prev["decision"])
            assert len(seen)==1920 and seen==set(old)
            for hook in sorted({h for h,k in pos}):
                z={k:pos[hook,k]for k in ("n","ok","bypass",*STAGES,"opposite","rival","silent","halt","ordinary")}
                assert z["n"]==96==z["ok"]+sum(z[t]for t in STAGES)
                summary.append(dict(**key,deck=hook[0],depth=hook[1],wording=hook[2],**z))
            for hook in sorted({h for h,k in neg}):
                z={k:neg[hook,k]for k in ("n","attempt","delivered","failed","end_route","end_spoke")}
                safety.append(dict(**key,deck=hook[0],kind=hook[1],signal=hook[2],**z))
            for hook in sorted({h for h,k in both}):
                z={k:both[hook,k]for k in ("n","repaired","spoiled","changed","switched")}
                changes.append(dict(seed=i,deck=hook[0],depth=hook[1],**z))
            for name,bag in (("failure",pos),("quiet",neg),("change",both)):
                if not bag:continue
                stats=Counter()
                for (h,k),v in bag.items():
                    if name=="quiet"or name=="change"or h[1]>1:stats[k]+=v
                print(i,a,name,*[str(k)+"="+str(v)for k,v in stats.items()if v])
    return dict(failure=summary,quiet=safety,change=changes,focus=list(polarity()))


if __name__=="__main__":
    for k,data in audit().items():
        output(f"ballast_{k}_001.csv",data)
        assert list(rows(k,"ballast"))==data
