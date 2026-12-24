"""WINGSPAR. Recover the decisions from public step and closed-loop action receipts."""
from pathlib import Path
from collections import defaultdict
import sys,math,csv,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table,M

KEYS=("old_crowd","new_crowd")+tuple("fresh_"+p for p in
    "single delay twins crowd reverse missing opposite sham exchange erase restart eight".split())
COUNTS={"single":115,"delay":109,"twins":64,"reverse":96,"crowd":96}
ARMS="dense eight three offset".split()


def grade(t):
    with (M/"signpostr_panels.csv").open(encoding="utf8",newline="")as f:
        refs={(int(v["seed"]),v["kind"],v["deck"]):v for v in csv.DictReader(f)
             if v["arm"]=="contrast"and v["panel"]=="crowd"}
    def ident(x):return x["seed"],x["kind"],x["arm"]
    steps=defaultdict(list)
    for z in t["steps"]:
        assert math.isfinite(float(z["loss"])+float(z["norm"]))
        assert 0<=z["right"]<=384
        steps[ident(z)].append(z)
    sets=defaultdict(dict)
    for z in t["panels"]:
        s=sets[ident(z)]
        k=z["panel"]
        assert k in KEYS and k not in s
        s[k]=z
        assert z["groups"]==128 and z["starts"]==256 and 0<=z["initial"]<=128
        assert z["initial"]==z["bits_first"].count("1")>=z["valid_pairs"]
        assert all(re.fullmatch("[a-f0-9]{64}",z[n])for n in ("card","world","evidence"))
        for code,c in (("first","initial"),("complete","complete"),("adoption","adoption"),("eligible","valid_pairs"),("selected","choice_groups")):
            bit=z["bits_"+code]
            assert len(bit)==129 and bit.startswith("p")and not set(bit[1:])-set("01")
            assert z[c]==bit.count("1")
        assert not any(x==y=="1"for x,y in zip(z["bits_complete"],z["bits_adoption"]))
        assert z["individuals"]>=2*z["complete"] and z["complete"]<=z["valid_pairs"]
        if k in KEYS[:2] and z["arm"]=="dense":
            ref=refs[z["seed"],z["kind"],k.split("_")[0]]
            assert ref["evidence"]==z["evidence"] and int(ref["complete"])==z["complete"]
    completed=defaultdict(dict)
    init=defaultdict(list)
    for q in t["fits"]:
        k=ident(q)
        i,a,b=k
        assert i in (1,2,3)and a in ("signed","gru")and b in ARMS
        assert q["state"]==66 and q["step"]in (110,1600)and q["batch"]==64 and float(q["lr"])==.003
        assert all(re.fullmatch("[a-f0-9]{64}",q[h])for h in ("initial","script","course","hand","previous","model","setting","pre","snapshot","endpoint"))
        learning=steps.pop(k)
        assert [x["j"]for x in learning]==list(range(1,q["step"]+1))
        assert learning[-1]["parameters"]==q["endpoint"]
        init[i].append((q["initial"],q["course"],q["hand"],q["budget"]))
        if q["step"]==1600:
            assert q["recovered"]==10
            if b=="dense":assert q["model"]==q["endpoint"]
        if q["verified"]:
            s=sets.pop(k)
            assert len(s)==len(KEYS)and q["step"]==1600
            assert len({s["fresh_"+p]["evidence"]for p in ("single","sham","delay","restart")})==1
            assert b not in completed[i,a]
            completed[i,a][b]=s
    assert not sets and not steps
    for v in init.values():assert len(set(v))==1
    for (i,a),arms in sorted(completed.items()):
        if set(arms)!=set(ARMS):continue
        for k in KEYS:assert len({z[k]["world"]for z in arms.values()})==1
        for b in ARMS:
            g=arms[b]
            def score(k,arm=b):return arms[arm][k]["complete"]
            def delta(k,arm="dense"):return score(k)-score(k,arm)
            regress=min(delta(k)for k in ("old_crowd","new_crowd","fresh_eight","fresh_single","fresh_twins","fresh_reverse"))
            spare=all(score("fresh_"+p)>=n for p,n in COUNTS.items())
            base="fresh_crowd"
            gain=delta(base)
            offset=delta(base,"offset")
            hazard=sum(max(0,g[k][j]-arms["dense"][k][j])for k in KEYS for j in ("held","out"))
            ok=not(score("fresh_missing")or score("fresh_erase")or hazard)
            wins,losses=0,0
            for x,y in zip(arms["dense"][base]["bits_complete"][1:],g[base]["bits_complete"][1:]):
                wins+=y>x
                losses+=x>y
            assert gain==wins-losses
            t["decisions"].append(dict(seed=i,kind=a,arm=b,primary=score(base),gain=gain,offset=offset,
                wins=wins,losses=losses,eight=score("fresh_eight"),close=score("fresh_twins"),
                change=score("fresh_reverse"),single=score("fresh_single"),worst=regress,
                floors=int(spare),hazard=hazard,controls=int(ok),
                passed=int(b=="eight"and gain>=8 and offset>=4 and regress>=-2 and spare and ok)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for name in ("fits","steps","panels"):t[name]=list(table("wingspar",name))
    grade(t)
    assert t["decisions"]==list(table("wingspar","decisions"))
    print("WINGSPAR",len(t["steps"]),len(t["panels"]),len(t["decisions"]))


if __name__=="__main__":check()
