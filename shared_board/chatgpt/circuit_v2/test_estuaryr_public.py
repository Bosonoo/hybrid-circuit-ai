"""Independent recount of paired action evidence and the prespecified screen."""
from collections import defaultdict
from pathlib import Path
import math
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table


def label(x):return x["seed"],x["model"],x["rule"]
def group(t):
    groups=defaultdict(list)
    summary={}
    for q in t["items"]:
        groups[label(q)+(q["trial"],)].append(q)
    number={}
    for k,rows in sorted(groups.items()):
        i,a,b,key=k
        assert len(rows)==128 and {z["j"] for z in rows}==set(range(128))
        tags={z["j"]:z["ok"]for z in rows}
        number[k]=tags
        shot=dict(seed=i,model=a,rule=b,trial=key,n=len(rows))
        for q in "prior proposed ok revert current opposite reached stuck leaks guard released".split():
            shot[q]=sum(z[q]for z in rows)
        assert shot["ok"]<=shot["prior"]and shot["ok"]+shot["revert"]<=shot["prior"]
        summary[k]=shot
    for k,row in summary.items():
        i,a,b,q=k
        base=number[i,a,"base",q]
        new=number[k]
        row["fixed"]=sum(new[j]>base[j] for j in base)
        row["spoiled"]=sum(new[j]<base[j] for j in base)
        assert row["ok"]==sum(base.values())+row["fixed"]-row["spoiled"]
        t["panels"].append(row)
    for i,a in sorted({k[:2]for k in summary}):
        def val(b,q,r="ok"):return summary[i,a,b,q][r]
        def change(q,b="base",r="ok"):return val("align",q,r)-val(b,q,r)
        direct=change("once_0")
        immediate=change("revise_0")
        repeated=change("retain_8")
        parallel=change("retain_8","parallel")
        one=change("retain_8","oneway")
        stale=change("revise_8","base","revert")
        old_gate=int(min(direct,immediate)>=-2 and repeated>=8 and min(parallel,one)>=4 and stale<=2)
        corrected=change("revise_8")
        chain=change("revise_8","chain")
        rotated=change("revise_8","rotate")
        protected=min(change(m+"_"+str(j),"chain")for m in ("once","retain")for j in (8,16))
        unrelated=min(change("near_revise_"+str(j),"chain")for j in (0,8))
        instrument=max(max(change(k[3],"chain",s)for s in ("stuck","leaks"))for k in summary
                        if k[:3]==(i,a,"align"))
        passed=old_gate*int(min(corrected,chain)>=8 and rotated>=4 and min(protected,unrelated)>=-2
                             and instrument<=0)
        t["decision"].append(dict(seed=i,model=a,direct=direct,immediate=immediate,retain=repeated,
              parallel=parallel,oneway=one,stale=stale,original=old_gate,corrected=corrected,
              chain=chain,rotate=rotated,protected=protected,neighbour=unrelated,guard=instrument,
              reflect=change("revise_8","reflect"),always=change("revise_8","always"),passed=passed))


def check():
    assert not sys.flags.optimize
    get=lambda k:list(table("estuaryr",k))
    t=defaultdict(list)
    runs=get("runs")
    fits={label(r)for r in runs}
    assert fits and len(fits)==len(runs)
    for z in runs:
        for k in ("source","deck","exam","replay","net","parent","events","states"):
            assert re.fullmatch("[0-9a-f]{64}",z[k])
        assert z["seed"]in (1,2,3)and z["model"]in ("signed","gru")
        assert z["rule"]in ("base","chain","oneway","parallel","align","always","reflect","rotate")
        assert z["levels"]==(32 if z["rule"]=="base"else 128)
        assert 0<=z["clipped"]<=z["operations"]
        assert 0<=z["opposed"]<=z["admit"]<=z["gates"]<=104*256
        assert 0<=z["altered"]<=96*z["admit"]
        if z["rule"]in ("base","chain","oneway","parallel"):assert z["gates"]==0
        if z["rule"]=="base":assert z["parity"]==2
    assert len({z["deck"]for z in runs})==1
    impulse=get("impulse")
    u=[1.,0.,0.,0.]
    times={row["events"]:row for row in impulse}
    assert sorted(times)==[0,1,4,8,16,32,64,128,256]
    for k in range(257):
        if k in times:
            z=times[k]
            assert abs(float(z["fast"])-u[0])<1.e-12
            assert abs(float(z["modes"])-u[0])<1.e-12
            assert abs(float(z["oneway"])-.875**k)<1.e-12
        a,b,c,d=u
        u=[a+(b-a)/8,b+(a-b)/16+(c-b)/32,c+(b-c)/64+(d-c)/128,d+(c-d)/256-d/512]
    t["items"]=get("items")
    seen=defaultdict(set)
    for q in t["items"]:
        key=label(q)
        assert key in fits
        seen[key].add(q["trial"])
        # An outcome word records valid clicks in both layouts of both histories.
        def ones(s):return int(q[s]).bit_count()
        assert 0<=q["actions"]<=15 and 0<=q["valid"]<=15
        assert q["prior"]==int(q["started"]==3)
        assert q["proposed"]==int(q["chosen"]==15)
        assert q["ok"]==int(q["actions"]==15 and q["started"]==3 and q["valid"]==15)
        assert q["revert"]==int(q["actions"]==0 and q["started"]==3 and q["valid"]==15)
        assert q["current"]==ones("actions")and q["reached"]==ones("valid")
        assert q["opposite"]==q["reached"]-q["current"]
        assert 0<=q["released"]<=4 and min(q["leaks"],q["guard"],q["stuck"])>=0
    for k in fits:
        assert len(seen[k])==19
    group(t)
    for name in ("panels","decision"):
        if t[name]:assert t[name]==get(name)
    print("ESTUARYR",len(runs),len(t["items"]),"matched pairs with repetitions",t["decision"])


if __name__=="__main__":
    assert sys.argv[1:]==["--public"]
    check()
