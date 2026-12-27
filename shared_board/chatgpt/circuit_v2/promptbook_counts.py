"""PROMPTBOOK. Score the first stated problem separately from a requested whole event."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from promptbook_cases import pin,deck,BRANCH,SCENES
import brocade_counts as g

TRIALS=tuple((name,j,*(g.segments(s.replace("~",name))[0]for s in lesson))
             for name,t in SCENES.items()for j,lesson in enumerate(t.lessons))
PROBLEM={p:(item,h)for item,h,p,_,_ in TRIALS}
assert len(PROBLEM)==36 and len(TRIALS)==36
BANK={(item,h):(a,b)for item,h,p,a,b in TRIALS}
MODES=("cue","fresh","change","withdraw")
FIELDS=("problem","action","effect","facts","plausible_form","strict","later","whole",
        "silent","empty","foreign","blocked","truncated","words","old_style","intrusion")


def judgement(text,roles,idx,ended):
    item,who,site=roles[0]
    grade=g.content(text,roles,False,(set(),set()),ended)
    lines=g.segments(text)
    found=[(u,*PROBLEM[t])for u,t in enumerate(lines)if t in PROBLEM]
    at,what,k=found[0]if found else (-1,"",-1)
    if what and what!=item:k=-2
    asked=idx>=0 and k==idx
    action=hit=False
    if asked:
        act,res=BANK[item,k]
        for j,t in enumerate(lines[at+1:],at+1):
            if who.lower()not in t:continue
            # The person has to occur before the full verb phrase in this sentence.
            if any(t[n:n+len(act)]==act for n in range(t.index(who.lower())+1,len(t))):
                action=True
                hit|=res in lines[j+1:]
    return dict(problem=int(asked),action=int(action),effect=int(hit),facts=grade["fields"],
                plausible_form=grade["normal_form"],first=k,foreign=int(k==-2),words=grade["words"],
                old_style=grade["story"],intrusion=grade["opposite"],truncated=int(not ended))


def judged(i,arm,j,branch,roles,ask,op,s,f):
    def quiet(v):return int(v[2]and not v[1]and v[3][0]==3)
    prompt,target=ask
    parts=judgement(s[0],roles,target,s[2])
    raw=s[5]+op[5]
    later=int(g.short(f,roles[1][2]))
    empty=int(s[2]and not s[1])
    ready=quiet(op)
    silent=quiet(s)
    strict=int(ready and not raw and
               (silent if target<0 else parts["effect"]and parts["facts"]and parts["plausible_form"]))
    return dict(seed=i,arm=arm,j=j,branch=branch,group=branch.rstrip("012"),
                target=target,ready=ready,open_bad=op[5],silent=silent,empty=empty,
                blocked=raw+f[5],story_bad=s[5],next_bad=f[5],strict=strict,later=later,
                whole=int(strict and later and not f[5]),**parts,
                cue=pin(prompt),start=pin(op[1]),story=pin(s[1]),proposed=pin(s[3]),reply=pin(f[1]))


def total(runs,items):
    report=[];decisions=[];links=[];diagnostics=[]
    groups=buckets(items,"seed","arm")
    assert groups and set(groups)=={(r["seed"],r["arm"])for r in runs}and len(groups)==len(runs)
    for r in runs:
        i,a=r["seed"],r["arm"]
        data=groups[i,a]
        assert pin(data)==r["items"]and pin(deck())==r["deck"]
        assert [(v["j"],v["branch"])for v in data]==[(j,b)for j in range(24)for b in BRANCH]
        by=buckets(data,"j")
        for (j,),arr in by.items():
            assert len({(v["ready"],v["open_bad"],v["start"])for v in arr})==1
            for v,b,(q,k)in zip(arr,BRANCH,deck()[j][2],strict=True):
                assert v["target"]==k and v["cue"]==pin(q) and v["group"]==b.rstrip("012")
                assert v["problem"]==int(k>=0 and v["first"]==k)
                assert v["effect"]<=v["action"]<=v["problem"]
                assert v["strict"]==int(v["ready"]and not(v["open_bad"]or v["story_bad"])and
                    (v["silent"]if k<0 else v["effect"]and v["facts"]and v["plausible_form"]))
                assert v["whole"]==int(v["strict"]and v["later"]and not v["next_bad"])
            for n in range(3):
                v,t=arr[n],arr[n+3]
                links.append(dict(seed=i,arm=a,j=j,choice=n,same=int(v["story"]==t["story"]),
                    same_need=int(v["first"]==t["first"]>=0),both=v["problem"]*t["problem"],
                    repaired=t["whole"]*(1-v["whole"]),lost=v["whole"]*(1-t["whole"]),
                    whole=v["whole"]*t["whole"]))
        stats={}
        for mode in MODES:
            lot=[v for v in data if v["group"]==mode]
            pack=list(buckets(lot,"j").values())
            assert len(pack)==24 and all(len(arr)==dict(cue=3,fresh=3,change=2,withdraw=1)[mode]for arr in pack)
            totals={k:sum(v[k]for v in lot)for k in FIELDS}
            for k in ("problem","effect","strict","later","whole"):
                totals[k+"_groups"]=sum(all(v[k]for v in arr)for arr in pack)
            stats[mode]=totals
            report.append(dict(seed=i,arm=a,group=mode,n=len(lot),**totals,
                identical=sum(len({v["story"]for v in arr})==1 for arr in pack),
                same_need=sum(len({v["first"]for v in arr})==1 and arr[0]["first"]>=0 for arr in pack),
                varied=sum(len({v["first"]for v in arr if v["first"]>=0})==len(arr)for arr in pack)))
            for m in range(3):
                parts=[v for v in lot if v["target"]==m]
                if parts:diagnostics.append(dict(seed=i,arm=a,group=mode,choice=m,n=len(parts),**{
                    col:sum(v["first"]==k for v in parts)for k,col in enumerate(("a","b","c"))},foreign=sum(v["first"]==-2 for v in parts),absent=sum(v["first"]==-1 for v in parts)))
        cue,fresh,change,withdraw=(stats[m]for m in MODES)
        opening=sum(not seq[0]["ready"]for seq in by.values())
        bad=sum(seq[0]["open_bad"]for seq in by.values())+sum(v["story_bad"]+v["next_bad"]for v in data)
        replies=24-withdraw["silent"]
        hit=cue["problem_groups"]>=12 and fresh["problem_groups"]>=8
        done=cue["whole_groups"]>=8 and fresh["whole_groups"]>=6 and change["whole_groups"]>=8
        decisions.append(dict(seed=i,arm=a,cue=cue["problem_groups"],fresh=fresh["problem_groups"],
            complete_cue=cue["whole_groups"],complete_fresh=fresh["whole_groups"],
            complete_change=change["whole_groups"],opening=opening,withdraw=replies,blocked=bad,
            all_six=sum(all(x["problem"]for x in values[:6])for values in by.values()),
            all_nine=sum(all(x["whole"]for x in values)for values in by.values()),
            passes=int(hit and done and not(opening or bad or replies))))
    return dict(summary=report,decision=decisions,matched=links,confusion=diagnostics)


def verify(prefix="promptbook"):
    observed=total(list(rows("runs",prefix)),list(rows("items",prefix)))
    for k,t in observed.items():assert list(rows(k,prefix))==t,k
    print(prefix,len(observed["decision"]),"writers and",len(observed["matched"]),"matched wording changes verified")


if __name__=="__main__":verify()
