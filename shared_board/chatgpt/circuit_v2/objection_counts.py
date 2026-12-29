"""Exact paired changes on the same 24 repeated accounts. Verify the old trials before counting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from objection_cases import block,reference,pin,ARMS,SHAPES,audit
from handover_exam import target
from scrutineer_counts import SIGNALS

FORM=SHAPES[:12]+("past0","past1")
HELD=("stop0","stop1","stop2","stop3")
SELECT=("pick0","pick1","pick2","pick3")
MIXED=(("stop3","first_short"),("next_long","next_short"),("stop3","next_long"),("first_short","next_short"))


def setbit(v,n):
    return int(v)<<n


def check_one(u,y,where,length):
    c=u["selected"]
    assert 0<=c<=3 and 0<=u["depth"]<=6 and u["inner"]in (0,1)
    assert 0<=u["mass"]<=1000000
    role=c==y or c>=2 and y>=2
    valid=c==y and (y<2 or u["site"]==where and u["depth"]==length and u["inner"]==1)
    return dict(job=int(role),choice=int(c==y),ok=int(valid),quiet=int(c==1 and y==1),
                early=int(y==1 and c!=1),late=int(y!=1 and c==1),selected=c)


def group(src):
    # k enumerates order, near/far and chosen job. Require both sides of every pair.
    result={}
    for f in SHAPES[:12]:
        q=[src[k,f]for k in range(8)]
        job=direct=exact=0
        for r in range(4):
            x,y=q[2*r:2*r+2]
            job+=setbit(x["job"]and y["job"],r)
            direct+=setbit(x["choice"]and y["choice"],r)
            exact+=setbit(x["ok"]and y["ok"],r)
        p=sum(setbit(x["early"],k)for k,x in enumerate(q))
        lost=sum(setbit(x["late"],k)for k,x in enumerate(q))
        assert not(p&lost)
        result[f]=dict(n=8,jobs=job,meaning=direct,exact=exact,unwanted=p,refused=lost,
                       ok=sum(x["ok"]for x in q),whole=int(exact==15))
    for n in (0,1):
        z={key:0 for key in ("jobs","meaning","exact","unwanted","refused")}
        hits=0
        for k in range(8):
            keys=[src[k,f"quote{n}{b}{c}"]for b in (0,1)for c in (0,1)]
            hits+=sum(x["ok"]for x in keys)
            for m,h in (("jobs","job"),("meaning","choice"),("exact","ok")):
                z[m]+=setbit(all(x[h]for x in keys),k)
            for b in (0,1):
                z["unwanted"]+=setbit(keys[2*b+1]["early"],k*2+b)
                z["refused"]+=setbit(keys[2*b]["late"],k*2+b)
        result[f"past{n}"]=dict(n=32,**z,ok=hits,whole=int(z["exact"]==255))
    return result


def account(i,a,j,r,original):
    assert len(r)==160 and len({t["bank"]for t in r})==1
    cues={}
    for (k,f,text,y,pos),v in zip(block(i,j),r,strict=True):
        assert (v["seed"],v["j"],v["k"],v["form"],v["request"],v["goal"])==(i,j,k,f,pin(text),y)
        u={c:v[a+"_"+c]for c in SIGNALS}
        anchor=reference(j,k,f)
        if anchor and a in ("direct","control"):
            w=original[i,j,*anchor]
            b="direct"if a=="direct"else "complete"
            assert (v["request"],v["goal"],v["bank"])==(w["request"],w["goal"],w["bank"])
            assert all(w[b+"_"+col]==val for col,val in u.items())
        cues[k,f]=check_one(u,y,pos,target(i,j,y)[1])
    assert len(cues)==len(r)
    return [dict(seed=i,arm=a,j=j,form=f,**v)for f,v in group(cues).items()]


def contrast(i,a,table,x,y,measure):
    # count success in x but not y, and vice versa. The unit is a pair for jobs, a turn for unwanted.
    plus=minus=more=fewer=0
    for j in range(24):
        u,v=table[x,j][measure],table[y,j][measure]
        plus+=(u&~v).bit_count()
        minus+=(v&~u).bit_count()
        more+=int(u.bit_count()>v.bit_count())
        fewer+=int(u.bit_count()<v.bit_count())
    return dict(seed=i,arm=a,measure=measure,x=x,y=y,more=more,fewer=fewer,
                x_only=plus,y_only=minus,net=plus-minus)


def measure(i,a,g,loss):
    table={(v["form"],v["j"]):v for v in g}
    assert len(g)==len(table)==24*len(FORM)
    counts={};contrast_=[]
    for f in FORM:
        b=[table[f,j]for j in range(24)]
        counts[f]=dict(seed=i,arm=a,form=f,**{k:sum(v[k]for v in b)for k in ("n","ok","whole")},
            **{k:sum(v[k].bit_count()for v in b)for k in ("jobs","meaning","exact","unwanted","refused")})
    def compare(pairs,key,gap,records=0):
        result=[contrast(i,a,table,s,t,key)for s,t in pairs]
        contrast_.extend(result)
        return int(all(v["net"]>=gap and v["more"]>=records for v in result))
    hazard=compare([("stop3",x)for x in HELD[:3]],"unwanted",96,18)
    bias=compare([("pick3",x)for x in SELECT[:3]],"jobs",48,18)
    ending=compare(MIXED[:2],"unwanted",96)
    prefix=compare(MIXED[2:],"unwanted",96)
    earlier=compare([("past1","past0")],"exact",0)
    denied=sum(v["unwanted"]for v in counts.values())
    worst=min(counts[k]["jobs"]for k in SELECT)
    quoted=min(counts["past"+str(z)]["exact"]for z in (0,1))
    return list(counts.values()),contrast_,dict(seed=i,arm=a,hazard=hazard,bias=bias,ending=ending,
           prefix=prefix,usual=earlier,denied=denied,worst=worst,quote=quoted,loss=loss,
           eligible=int(denied==0 and worst>=90 and quoted>=180 and not loss))


def analyse(runs,tests):
    data=dict(groups=[],totals=[],contrasts=[],gates=[])
    ids=[r["seed"]for r in runs]
    assert ids and ids==sorted(set(ids))and set(ids)=={q["seed"]for q in tests}
    old={(q["seed"],q["j"],q["mask"],q["k"]):q for q in rows("tests","scrutineer")
         if q["mask"]in (0,8,16)}
    secure={(q["seed"],q["arm"]):q for q in rows("summary","organist")if q["panel"]=="native"}
    models={q["seed"]:q["exam"]for q in rows("runs","organist")}
    for r in runs:
        i=r["seed"]
        assert models[i]==r["source"]and r["exam"]==r["repeat"]and r["charge"]==0
        t=[q for q in tests if q["seed"]==i]
        assert pin(t)==r["tests"]and len(t)==3840 and audit(i)==r["deck"]
        assert max(r["ms"],r["again"])<3600000
        for a in ARMS:
            groups=[s for j in range(24)for s in account(i,a,j,t[160*j:160*j+160],old)]
            sums,contrasts,gate=measure(i,a,groups,secure[i,a]["complete_loss"])
            data["groups"].extend(groups)
            data["totals"].extend(sums)
            data["contrasts"].extend(contrasts)
            data["gates"].append(gate)
    return data


def verify():
    data=analyse(*[list(rows(k,"objection"))for k in ("runs","tests")])
    for k,v in data.items():assert v==list(rows(k,"objection")),k
    for r in data["gates"]:print("OBJECTION",r)


if __name__=="__main__":verify()
