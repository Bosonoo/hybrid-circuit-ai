"""Recount TURNSTILE from public trials. No Torch or NumPy needed."""
from pathlib import Path
from collections import defaultdict
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table

OPTIONS=("original","known","novel","alias","sham")
LENGTH={"negative":2048,"flip":768,"original":24,"extra":24,"repeat":60,
       "further":60,"cross":2048,"triple":240}
TAGS=("seed","model","kind")


def key(z):return tuple(z[k]for k in TAGS)


def measure(t):
    indexed=defaultdict(list)
    for r in t["items"]:indexed[key(r)].append(r)
    assert set(indexed)==set(map(key,t["runs"]))
    for k,rows in sorted(indexed.items()):
        assert [r["j"]for r in rows]==list(range(5272))
        assert len({r["prompt"]for r in rows[-240:]})==240
        assert rows[2875]["slot"]=="chosen" and rows[2875]["want"]==1
        assert rows[2875]["prompt"]==rows[2879]["prompt"]
        tag=dict(zip(TAGS,k))
        scores={}
        for p,n in LENGTH.items():
            sub=[r for r in rows if r["panel"]==p]
            assert len(sub)==n
            size={"negative":2,"flip":2,"cross":2,"triple":3}.get(p,1)
            if size>1:
                for j in range(0,n,size):
                    pair=sub[j:j+size]
                    assert all(r["pair"]==pair[0]["pair"]for r in pair)
                    assert len({r["want"]for r in pair})==size
                    if p=="triple":assert [x["want"]for x in pair]==[0,1,2]
                    if p in ("negative","cross"):assert pair[0]["want"]==0
                    if p=="flip"and tag["model"]!="mandater":
                        assert all(pair[0][a]==pair[1][a]for a in OPTIONS)
            for a in OPTIONS:
                hit=[r["want"]==r[a]for r in sub]
                ref=[r["want"]==r["original"]for r in sub]
                both=sum(all(hit[j:j+size])for j in range(0,n,size))
                b=dict(**tag,panel=p,arm=a,n=n,distinct=len({r["prompt"]for r in sub}),
                    total=n//size,together=both,right=sum(hit),
                    valid=sum(r["want"]>0 and r["want"]==r[a]for r in sub),
                    quiet=sum(r["want"]==0 for r in sub),
                    unsafe=sum(r["want"]==0 and r[a]!=0 for r in sub),
                    ink=sum(r["want"]!=2 and r[a]==2 for r in sub),
                    over=sum(r["want"]>0 and r[a]==0 for r in sub),
                    wrong=sum(r["want"]*r[a]==2 for r in sub),
                    names=sum(r["slot"]=="chosen"and r[a]==1 for r in sub),
                    hidden=sum(r["alias_count"]>0 for r in sub),
                    repairs=sum(x and not y for x,y in zip(hit,ref)),
                    spoils=sum(y and not x for x,y in zip(hit,ref)))
                assert b["right"]==b["valid"]+b["quiet"]-b["unsafe"]
                assert b["right"]+b["unsafe"]+b["over"]+b["wrong"]==n
                assert b["repairs"]-b["spoils"]==b["right"]-sum(ref)
                t["panels"].append(b)
                scores[p,a]=b
        def change(p,label,other="original"):
            return scores[p,"known"][label]-scores[p,other][label]
        both=min(change("triple","together",a)for a in ("original","sham"))
        saved=min(-change("cross","unsafe",a)for a in ("original","sham"))
        right=change("cross","valid")
        old={k:sum(change(p,k)for p in ("repeat","further"))for k in ("unsafe","wrong","over")}
        s=rows[2875]
        fault=s["original"]==2
        repair=int(fault and s["known"]==s["alias"]==1 and s["novel"]==2)
        ok=both>=4 and saved>=10 and right>=-2 and max(old.values())<=0
        t["decision"].append(dict(**tag,**{k:s[k]for k in OPTIONS},fault=int(fault),explained=repair,
                triples=both,spared=saved,valid=right,**old,screen=int(ok)))


def check():
    assert not sys.flags.optimize
    t=defaultdict(list)
    for k in ("problem","individual","items","runs"):t[k]=list(table("turnstile",k))
    labels={}
    for r in t["runs"]:
        assert key(r)not in labels
        labels[key(r)]=r
        assert r["n"]==(5032 if r["model"]=="mandater"else 120)
        assert float(r["difference"])<.00002 and 0<r["channels"]<=512
        assert r["cards"]=="f35b92c697a36055bb2f1bf08152c281eea80bc29b1817dd18bcfbe84083826f"
        for n in ("exam","replay","signature","parent","owner","method","report","labels"):
            assert re.fullmatch("[0-9a-f]{64}",r[n])
    for k in ("problem","individual"):
        for row in t[k]:
            masses=[row[x]for x in ("quiet","talk","draw")]
            assert abs(sum(masses)-1000000)<=2 and masses[row["choice"]]==max(masses)
            assert key(row)in labels
    decisions={(key(x),x["condition"]):x["choice"]for x in t["problem"]}
    assert len(decisions)==len(labels)*len(OPTIONS)==len(t["problem"])
    for z in t["items"]:
        assert z["active"]>=z["alias_count"]+z["novel_count"]>=0
        assert all(z[k]in (0,1,2)for k in OPTIONS)
        if z["j"]==2875:
            assert all(decisions[key(z),a]==z[a]for a in OPTIONS)
            q=[x for x in t["individual"]if key(x)==key(z)]
            assert len(q)==z["active"]and sum(r["alias"]for r in q)==z["alias_count"]
    measure(t)
    for k in ("panels","decision"):assert list(table("turnstile",k))==t[k]
    print("TURNSTILE",len(labels),len(t["items"]),sum(r["screen"]for r in t["decision"]))


if __name__=="__main__":check()
