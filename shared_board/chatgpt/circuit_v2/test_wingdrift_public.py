"""Recompute realised write margins, repairs and paired access-switch controls."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import sys,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_propername_public import table,M

SIZES=("dense","three")
CUT=.00001


def judge(t):
    sources={(v["seed"],v["kind"],v["arm"],v["panel"]):v for v in table("wingspar","panels")}
    records=defaultdict(dict)
    samples=defaultdict(dict)
    for z in t["runs"]:
        i,k,a,l,m=(z[x]for x in ("seed","kind","arm","later","panel"))
        assert i in (1,2,3)and k in ("signed","gru")and l in SIZES and a in SIZES
        assert m in ("eight","reverse")or (m=="crowd"and a==l)
        assert all(re.fullmatch("[a-f0-9]{64}",z[q]) for q in (
           "scripts","weights","hand","source","parent","fit","again","states","initial","first","world","evidence"))
        assert 0<=float(z["error"])<CUT
        b=records[i,k]
        assert (a,l,m)not in b
        b[a,l,m]=z
        v=sources[i,k,a,"fresh_"+m]
        assert v["world"]==z["world"]
        if a==l:assert v["evidence"]==z["evidence"]
        for name in ("complete","selected","eligible","first"):
            key="bits_"+name
            assert re.fullmatch("p[01]{128}",z[key])
            if a==l:assert v[key]==z[key]
        assert z["bits_complete"].count("1")==z["won"]
        assert z["bits_selected"].count("1")==z["choice"]
        assert z["bits_eligible"].count("1")==z["valid"]
        assert z["bits_first"].count("1")==z["acquired"]
    for z in t["traces"]:
        key=(z["seed"],z["kind"],z["arm"],z["j"])
        j=z["lesson"]
        assert 0<=z["j"]<256 and 0<=j<=8 and j not in samples[key]
        q,r,u,v,w,seen,err=[float(z[k])for k in ("total","first","later","write","loss","seen","error")]
        assert seen in (0.,1.)and 0<=err<CUT and abs(q-r-u)<CUT
        assert all(math.isfinite(x)for x in (q,r,u,v,w))
        samples[key][j]=(q,r,u,v,w,seen)
    for (i,k),d in sorted(records.items()):
        assert len(d)==10
        cases={}
        for a in SIZES:
            rows=[v for v in d.values()if v["arm"]==a]
            for label in ("first","initial","weights","hand","source","parent","scripts","fit","again"):
                assert len({z[label]for z in rows})==1
            assert d[a,a,"crowd"]["states"]==d[a,a,"eight"]["states"]
            x=[samples.pop((i,k,a,j))for j in range(256)]
            for u in x:
                prev=0.
                for n in range(9):
                    q,r,h,v,w,_=u[n]
                    assert abs(q-prev-v-w)<CUT
                    if n==0:assert h==0 and q==r
                    prev=q
            cases[a]=x
            for j,m in ((4,"crowd"),(8,"eight")):
                primary=d[a,a,m]
                four=primary["bits_complete"][1:]
                ref=d["dense","dense",m]["bits_complete"][1:]
                ups=sum(u>v for u,v in zip(four,ref))
                downs=sum(u<v for u,v in zip(four,ref))
                assert ups-downs==primary["won"]-d["dense","dense",m]["won"]
                for n,f in enumerate(four):
                    if f=="1":assert all(x[2*n+t][j][0]>=-CUT for t in range(2))
                t["flows"].append(dict(seed=i,kind=k,arm=a,length=j,won=primary["won"],repairs=ups,spoils=downs,
                    wrong_now=sum(z[0][0]>CUT and z[j][0]<-CUT for z in x),
                    recovered=sum(z[0][0]<-CUT and z[j][0]>CUT for z in x),
                    four_loss=sum(z[4][0]>CUT and z[j][0]<-CUT for z in x),
                    four_return=sum(z[4][0]<-CUT and z[j][0]>CUT for z in x)))
        assert len({z["first"]for z in d.values()})==1
        use=[j for j in range(256)if all(cases[a][j][0][0]>CUT and cases[a][j][0][5]for a in SIZES)]
        assert use
        def med(fun,arm=None):
            def point(a,j):return fun(cases[a][j])
            return median(point(arm,j)if arm else point("three",j)-point("dense",j)for j in use)
        opening=med(lambda q:q[0][0])
        delta=lambda a,k:d[a,"three",k]["won"]-d[a,"dense",k]["won"]
        hazard=max(d[a,"three",z][k]-d[a,"dense",z][k]for a in SIZES for z in ("eight","reverse")for k in ("held","stray"))
        assert len(use)<=256
        for n in (4,8):
            frac=med(lambda q:q[n][1]/q[0][0])
            gain=min(delta(a,"eight")for a in SIZES)
            change=min(delta(a,"reverse")for a in SIZES)
            t["summary"].append(dict(seed=i,kind=k,length=n,eligible=len(use),excluded=256-len(use),
               initial=opening,r0=med(lambda q:q[0][0],"dense"),r3=med(lambda q:q[0][0],"three"),
               ratio=frac,survival=med(lambda q:q[n][1]),interference=med(lambda q:-q[n][2]),
               advantage=med(lambda q:q[n][0]),dense_gain=delta("dense","eight"),three_gain=delta("three","eight"),
               dense_change=delta("dense","reverse"),three_change=delta("three","reverse"),hazard=hazard,
               joint=int(n==8 and len(use)>=192 and opening<0 and frac>0),
               causal=int(n==8 and gain>=4 and change>=-2 and hazard<=0)))
    assert not samples


def check():
    t=defaultdict(list)
    assert not sys.flags.optimize
    for k in ("runs","traces"):t[k]=list(table("wingdrift",k))
    judge(t)
    assert t["flows"]==list(table("wingdrift","flows"))
    rows=list(table("wingdrift","summary"))
    for z in rows:
        for field in ("initial","r0","r3","ratio","survival","interference","advantage"):
            z[field]=float(z[field])
    assert t["summary"]==rows
    print("WINGDRIFT",len(t["runs"]),len(t["traces"]),[z["joint"]for z in t["summary"]if z["length"]==8])


if __name__=="__main__":check()
