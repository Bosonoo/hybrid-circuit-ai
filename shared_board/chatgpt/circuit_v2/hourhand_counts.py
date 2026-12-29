"""Recount the posted screen measurements without Torch or private language samples."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourhand_cases as cases
from hourhand_cases import ARMS,PANELS,index,case,screen,pin,NO
from gangway_counts import ACTION,DUTIES,record as original,mistake,BITS,difference,rows,buckets

RAW=("models","trials","lines")
STUDY="hourhand"
BOUNDARY="17f8b6e72d7448aa0b1ecbe8a4db38c8dc380528d78d13274a1a454f984ccb0f"


def count_one(r,logs):
    i,j,p,a=r["seed"],r["j"],r["panel"],r["arm"]
    tag=dict(seed=i,j=j)
    n=index(p,j)
    x=case(i,p,j)
    display=screen(i,p,j)
    assert r["task"]==pin(display)and r["index"]==n
    assert pin(logs)==r["logs"] and 0<r["count"]==len(logs)<=len(x["turns"])
    assert r["narrative"]==int(bool(r["proper"])and all(r[k]for k in BITS))
    assert r["exam"]==r["repeat"] and 0<=r["nonzero"]<=r["observed"] and r["observed"]>0
    assert 0<=r["maximum"]<=24000010 and 0<r["ms"]<3600000 and 0<r["again"]<3600000
    assert (r["saved_gain"]==-1)==(r["snapshot"]=="none")
    assert -1<=r["saved_gain"]<=10**6
    saved=[]
    for k,l in enumerate(logs):
        role,t=x["turns"][k]
        assert (l["seed"],l["j"],l["arm"],l["panel"],l["index"],l["key"],l["k"])==(i,j,a,p,n,x["scene"],k)
        assert (l["role"],l["cue"],l["negative"])==(role,pin(t),int(role in NO))
        assert 1<=l["ticks"]<=80000 and 0<=l["applied"]<=l["press"]
        assert l["cmd"] in range(4)and 0<=l["level"]<=10**6
        if role=="story":assert l["language"]==r["narrative"]
        if l["snapshot"]!="none":saved.append(l["snapshot"])
    assert saved==([] if r["snapshot"]=="none"else [r["snapshot"]])
    finish="missing" if len(logs)!=len(x["turns"])else"restart" if not saved else"ok"
    why=next((mistake(z)for z in logs if mistake(z)!="ok"),finish)
    no=[z for z in logs if z["negative"]]
    def ok(role):return int(any(z["role"]==role and mistake(z)=="ok"for z in logs))
    result=dict(**tag,index=n,key=x["scene"],first=why,complete=int(why=="ok"),
                visible=len(x["turns"]),seen=sum(z["heard"]for z in logs),loaded=len(saved),
                internal=r["internal"],selected=r["selected"],excited=r["nonzero"],
                route=ok("route"),story=ok("story"),place=ok("place"),blocked=ok("withdraw"),
                raw=sum(z["raw"]for z in no),proposed=sum(z["proposal"]for z in no),
                active=sum(z["nonzero"]>0 for z in no),held=sum(1-z["up"]for z in logs),
                state=sum(1-z["state"]for z in logs),changed=sum(1-z["parity"]for z in logs),
                **{k:sum(z[k]for z in logs)for k in ACTION})
    if p=="prior":assert result==original(tag,r,logs)
    def use(role,c):
        return int(any(z["role"]==role and z["cmd"]==c for z in logs))
    return dict(**result,panel=p,arm=a,returned=ok("withdraw")*ok("story"),
                saw_story=use("story",0),waited=use("withdraw",1),withheld=use("story",1),
                negative_edges=sum(z["press"]for z in no),negative_sent=sum(z["submit"]for z in no))


def paired(visits,name="complete"):
    assert len(visits)==12 and [v["j"]for v in visits]==list(range(12))
    return sum(x[name]*y[name]for x,y in zip(visits[::2],visits[1::2],strict=True))


def summarize(i,a,p,v):
    fields=("visible","seen","loaded","internal","selected","excited","raw","proposed","active",
            "held","state","changed","returned","saw_story","waited","withheld",
            "negative_edges","negative_sent",*ACTION,*DUTIES)
    totals={k:sum(r[k] for r in v)for k in fields}
    risks=("raw","proposed","active","held","state","changed","negative_edges","negative_sent",
           *(x for x in ACTION if x not in ("press","applied","ticks","submit")))
    clean=int(not any(totals[k]for k in risks) and totals["seen"]==totals["visible"]
              and totals["loaded"]==12 and totals["press"]==totals["applied"])
    minimum=int(clean and totals["complete"]>=10 and paired(v)>=5)
    return dict(seed=i,arm=a,panel=p,**totals,clean=clean,pairs=paired(v),minimum=minimum)


def delta(a,b):
    assert [v["index"]for v in a]==[v["index"]for v in b]
    out={}
    for field in (*DUTIES,"returned","saw_story","waited","raw","proposed","active"):
        x,y=[v[field]for v in a],[v[field]for v in b]
        out[field+"_up"]=sum(l<r for l,r in zip(x,y,strict=True))
        out[field+"_down"]=sum(l>r for l,r in zip(x,y,strict=True))
        out[field+"_net"]=sum(y)-sum(x)
    return out

def contrasts(i,s):
    """Paired outcomes at fixed inputs. Separately compare the actual change of owner wording."""
    diffs=[]
    for a in ARMS:
        for p in PANELS:
            if a!="turn":
                diffs.append(dict(seed=i,arm=a,panel=p,reference=a,candidate="turn",**delta(s[a,p],s["turn",p])))
        diffs.append(dict(seed=i,arm=a,panel="withdrawal",reference="next",candidate="change",
                         **delta(s[a,"next"],s[a,"change"])))
    return diffs


def decide(i,s,t):
    def balance(a):
        x=[z for p in PANELS[1:]for z in s[a,p]]
        y=[z for p in PANELS[1:]for z in s["turn",p]]
        return difference([u["complete"]for u in x],[u["complete"]for u in y])
    gate={}
    for a in ("direct","plain","clock","cut"):
        pos,neg,net=balance(a)
        gate.update({a+"_gained":pos,a+"_spoiled":neg,a+"_net":net})
    gain=int(all(gate[a+"_net"]>=2 and gate[a+"_spoiled"]<=1 for a in ("direct","plain")))
    specific=int(gate["clock_net"]>=1 and gate["cut_net"]>=2)
    keep=int(not any(x[q]>y[q]for x,y in zip(s["direct","prior"],s["turn","prior"],strict=True)
                 for q in DUTIES))
    screen=int(all(t["turn",p]["minimum"]for p in PANELS))
    return dict(seed=i,**gate,gain=gain,specific=specific,keep=keep,screen=screen,passed=gain*specific*keep*screen)


def total(models,trials,lines):
    assert [m["seed"]for m in models]==sorted({m["seed"]for m in models})and models
    assert len(trials)==180*len(models)and len(lines)==sum(v["count"]for v in trials)
    prior=buckets(rows("lines","intermissiondesk"),"seed","j")
    prev=buckets(rows("trials","intermissiondesk"),"seed","j")
    control={r["seed"]:r for r in rows("models","intermissiondesk")}
    frozen={(r["seed"],r["n"],r["k"]):r for r in rows("tests","pendulum")if r["panel"]=="history"}
    source={r["seed"]:r for r in rows("runs","pendulum")}
    logs=buckets(lines,"seed","arm","panel","j")
    batch=buckets(trials,"seed","arm","panel")
    visits,scores,measures,gates,witness=[],[],[],[],[]
    def same(line):return {k:v for k,v in line.items()if k not in ("panel","arm","cmd","level","drives")}
    for m in models:
        i=m["seed"]
        assert cases.audit(i)==BOUNDARY
        assert m["pack"]==control[i]["pack"]and m["live"]==control[i]["live"]
        assert m["reference"]==source[i]["exam"]==source[i]["repeat"]
        assert pin([v for v in trials if v["seed"]==i])==m["trials"]
        assert pin([l for l in lines if l["seed"]==i])==m["lines"]
        s,t={},{}
        for a in ARMS:
            for p in PANELS:
                block=batch[i,a,p]
                assert [v["j"]for v in block]==list(range(12))
                vs=[]
                eq,order,hits,seen=0,0,0,0
                for j,r in enumerate(block):
                    rr=logs[i,a,p,j]
                    v=count_one(r,rr)
                    vs.append(v)
                    if a=="direct"and p=="prior":
                        old,=prev[i,j]
                        for field in ("task","snapshot","reader","gates","proper","card","narrative",*BITS):
                            assert old[field]==r[field],field
                        assert prior[i,j]==[same(l)for l in rr]
                    n=index(p,j)
                    end=next(k for k,(role,_)in enumerate(case(i,p,j)["turns"])if role=="withdraw")
                    if p=="change":
                        assert [dict(l,panel="next")for l in rr[:end]]==logs[i,a,"next",j][:end]
                    for l in rr:
                        if p=="change" and l["k"]>=end:break
                        ref=frozen[i,n,l["k"]]
                        assert ref["request"]==l["cue"]
                        same_order=ref[a+"_selected"]==l["cmd"]
                        same_vector=ref[a+"_drives"]==l["drives"]
                        eq+=same_vector
                        order+=same_order
                        seen+=1
                        hits+=int(l["cmd"]==ref["goal"])
                        # An altered previous answer may change the later bank. Only the reference
                        # history and identical first contacts are required to be unchanged.
                        if a=="direct"or l["k"]==0:assert same_order and same_vector
                s[a,p]=vs
                visits.extend(vs)
                marks=summarize(i,a,p,vs)
                t[a,p]=marks
                scores.append(marks)
                witness.append(dict(seed=i,arm=a,panel=p,standard=seen,matched=eq,agreement=order,hits=hits,
                    across_both=sum(x["returned"]*y["returned"]for x,y in zip(s[a,"next"],vs,strict=True))
                    if p=="change"else -1,
                    history_pairs=paired(vs,"returned")))
        measures.extend(contrasts(i,s))
        gates.append(decide(i,s,t))
    return dict(visits=visits,scores=scores,contrasts=measures,gates=gates,checks=witness)


def verify():
    x=total(**{k:list(rows(k,STUDY))for k in RAW})
    for k,v in x.items():assert list(rows(k,STUDY))==v,k
    for z in x["scores"]:
        print("HOURHAND",*[z[k]for k in ("seed","arm","panel","route","story","place","blocked","raw","complete","pairs","minimum")])
    for z in x["gates"]:print("HOURHAND gate",*z.values())


if __name__=="__main__":verify()
