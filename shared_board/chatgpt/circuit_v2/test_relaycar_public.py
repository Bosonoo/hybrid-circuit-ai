"""RELAYCAR. Compare two histories only while both have the same correct prefix."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_railpass_public as s
from test_propername_public import table
from test_railpass_public import c


def unpack(z,n):
    raw=z.replace(".","")
    vals=[c.SYMBOLS.index(v)for v in raw]
    assert len(vals)==n and c.code(vals)==z
    return vals


def compare(key,ordinary,seq):
    assert len(ordinary)==3 and len(seq)==s.LEGS
    choices={}
    for a,b,g in zip(ordinary,c.SETS,c.deck(),strict=True):
        assert a["deck"]==b
        values=unpack(a["choices"],len(g))
        for (place,service,_),answer in zip(g,values,strict=True):
            assert (place,service)not in choices
            choices[place,service]=answer
    assert len(choices)==c.N*c.N
    origin,lines=s.cards()
    expected=s.truth()
    actual=[unpack(v["output"],s.N)for v in seq]
    assert [v["leg"]for v in seq]==list(range(1,s.LEGS+1))
    rows=[]
    tapes=[]
    diffs=Counter()
    for j,f in enumerate(origin):
        stop=stop_iso=0
        source=f
        category="both"
        same=0
        for n,(q,g,u)in enumerate(zip(lines,expected,actual,strict=True),1):
            dest=u[j]
            if not stop_iso:
                separate=choices[source,q[j]]
                if n==1:assert separate==dest
            if not stop and not stop_iso and (dest!=g[j]or separate!=g[j]):
                if dest==g[j]:category="rescue"
                elif separate==g[j]:category="context"
                else:
                    category="shared"
                    same=int(dest==separate)
                diffs[n,category]+=1
            if not stop and dest!=g[j]:stop=n
            if not stop_iso and separate!=g[j]:stop_iso=n
            if not stop_iso:source=separate
            if stop and stop_iso:break
        assert (category=="both")==bool(not stop and not stop_iso)
        tapes.append((stop,stop_iso,category,same))
    for n in range(1,s.LEGS+1):
        a=[int(not x or x>n)for x,y,z,w in tapes]
        b=[int(not y or y>n)for x,y,z,w in tapes]
        keep=sum(x*y for x,y in zip(a,b))
        shared=sum(not x and not y for x,y in zip(a,b))
        cxt=diffs[n,"context"]
        gain=diffs[n,"rescue"]
        early=diffs[n,"shared"]
        assert s.N-keep==sum(y for (i,k),y in diffs.items()if i<=n)
        rows.append(dict(**key,leg=n,actual=sum(a),independent=sum(b),both=keep,failed=shared,
            gained=sum(a)-keep,lost=sum(b)-keep,context=cxt,rescue=gain,shared=early,
            same_bad=sum(same for x,y,cat,same in tapes if x==n and cat=="shared"),
            first_actual=sum(x==n for x,y,z,w in tapes),first_other=sum(y==n for x,y,z,w in tapes)))
    end=rows[-1]
    net=end["independent"]-end["actual"]
    summary=dict(**key,n=s.N,actual=end["actual"],independent=end["independent"],delta=net,
                 same_ok=end["both"],same_fail=end["failed"],only_actual=end["gained"],only_reset=end["lost"],
                 proof=c.seal(tapes))
    for k in ("context","shared","rescue","same_bad","first_actual","first_other"):
        summary[k]=sum(z[k]for z in rows)
    assert summary["context"]+summary["rescue"]+summary["shared"]==s.N-summary["same_ok"]
    assert summary["first_actual"]+summary["actual"]==summary["first_other"]+summary["independent"]==s.N
    summary["focus"]=int(net*10>=s.N and 2*summary["context"]>=s.N-summary["same_ok"])
    summary["independent_pass"]=int(all(rows[n-1]["independent"]*100>=s.N*p for n,p in ((2,90),(8,80),(32,75))))
    return rows,summary


def compute(source):
    groups=defaultdict(list)
    active=lambda v:(v["learner"],v["seed"],v["arm"])
    for r in source["routes"]:
        if r["test"]=="self":groups[active(r)].append(r)
    base=defaultdict(list)
    for r in source["ordinary"]:base[active(r)].append(r)
    control={active(r):r for r in source["goals"]}
    assert set(groups)==set(base)==set(control)
    t=defaultdict(list)
    for f,i,a in sorted(groups):
        k=f,i,a
        rows,tot=compare(dict(learner=f,seed=i,arm=a),base[k],groups[k])
        for j in (2,8,16,32):assert control[k]["self"+str(j)]==rows[j-1]["actual"]
        t["curves"].extend(rows)
        t["counts"].append(tot)
    for f in s.FAMILIES:
        for a in s.KEEP:
            batch=[r for r in t["counts"]if (r["learner"],r["arm"])==(f,a)]
            if len(batch)<3:continue
            assert len({v["seed"]for v in batch})==3
            keep=sum(v["focus"]for v in batch)
            worst=min(v["delta"]for v in batch)
            t["verdict"].append(dict(learner=f,arm=a,improved=keep,worst=worst,
               prior=int(keep>=2 and worst*100>=-2*s.N),enough=int(all(v["independent_pass"]for v in batch))))
    return t


def read():
    return compute({k:list(table("railpass",k))for k in ("goals","routes","ordinary")})


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=read()
    assert len(t["counts"])>0
    for n in ("curves","counts","verdict"):assert t[n]==list(table("relaycar",n))
    print("RELAYCAR",len(t["counts"]),t["verdict"])
