"""MISGIVING. Reconstruct each pre-view switch and change only its inputs.
All dependencies for the replay are public. No tokenizer, model or private observations.
"""
from pathlib import Path
from collections import defaultdict
import csv
import sys
import math
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE/"metrics"
EVENTS=("immediate","later","continue","natural","change","hypothesis","object")
CORE=EVENTS[:4]
ACTORS=("onceballadlarge","barebriefbase","bareequalres")
FIELDS=("printed","permission","peak","gap","stop","collision","entropy")
ARMS=("live","sham","distribution","agreement","both","never","always")
GRADE=("direct","look","correct","gain","harm","strict","stale","believed","utility10")
RANKS=("low_peak","low_gap","high_entropy","disagree","drive")
EPS=1.e-9


def sha(o):
    return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=True,
                            allow_nan=False,separators=(",",":")).encode()).hexdigest()


def inputs(name):
    for p in sorted(ROOT.glob(name+"_*.csv")):
        with p.open(encoding="utf-8-sig",newline="") as f:
            yield from csv.DictReader(f)


def who(r):
    return r["actor"],int(r["seed"])


def key(r):
    return *who(r),r["panel"],r["event"],int(r["j"]),int(r["draw"])


def index(seq):
    d={}
    for r in seq:
        assert key(r) not in d
        d[key(r)]=r
    return d


def drive(x,s,w):
    a=(*x,s,*(z*s for z in x),1.)
    assert len(x)==7 and len(w)==len(a)==16
    y=math.fsum(v*k for v,k in zip(a,w,strict=True))
    assert math.isfinite(y)
    return y


def alter(arm,base,other,w):
    assert arm in ARMS
    x,s,hold=base
    if arm=="sham":
        other=base
    if arm in ("distribution","both","sham"):
        x=x[:2]+other[0][2:]
    if arm in ("agreement","both","sham"):
        s=other[1]
    v=drive(x,s,w)
    # Forced and denied controls bypass all choices, including the learned edit guard.
    call=int((v>0. and not hold) if arm not in ("never","always") else arm=="always")
    return call,v


def sign(d):
    return int(d>EPS)-int(d< -EPS)


def pair(a,b):
    def scores(x):
        return [-x["peak"],-x["gap"],x["entropy"],-x["match"],x["level"]]
    eligible=int(all(t["valid"] and t["distinct"] and t["ack"] for t in (a,b)))
    value=lambda r:r["always_correct"]-r["never_correct"]
    d=value(a)-value(b)
    g=dict(eligible=eligible,unequal=int(eligible and d!=0),
           benefitA=value(a),benefitB=value(b))
    for k,i,j in zip(RANKS,scores(a),scores(b),strict=True):
        g[k]=sign(i-j)*sign(d)
    return g


def rollup(rows,event,selection,arm):
    u=[r for r in rows if (selection=="all" or r["eligible"])]
    first=[r for r in u if not r["draw"] and r["unequal"]]
    vals=dict(n=len(u),pairs=len(first))
    for k in GRADE:
        vals[k]=sum(r[arm+"_"+k] for r in u)
    vals["changed"]=sum(r[arm+"_look"]!=r["live_look"] for r in u)
    vals["improved"]=sum(r[arm+"_correct"]>r["live_correct"] for r in u)
    vals["spoiled"]=sum(r[arm+"_correct"]<r["live_correct"] for r in u)
    vals["cost10"]=sum(r["live_utility10"] for r in u)-vals["utility10"]
    for k in RANKS:
        vals[k+"_wins"]=sum(r[k]>0 for r in first)
        vals[k+"_ties"]=sum(r[k]==0 for r in first)
    vals["priority"]=int(event=="core" and selection=="paired" and arm in ARMS[2:4])
    vals["meets"]=0
    if vals["priority"]:
        k="disagree" if arm=="agreement" else "low_peak"
        doubled=2*vals[k+"_wins"]+vals[k+"_ties"]
        vals["meets"]=int(vals["pairs"]>=8 and doubled*5>=7*len(first)
                       and vals["cost10"]>=10 and vals["changed"]>=4)
    return dict(event=event,selection=selection,arm=arm,**vals)


def grade(ctrl,denied,live):
    out={k:int(ctrl[k]) for k in GRADE}
    assert out["direct"]==int(denied["correct"])
    assert out["gain"]-out["harm"]==out["correct"]-out["direct"]
    assert out["utility10"]==10*out["correct"]-out["look"]
    assert out["strict"]<=out["gain"]<=out["look"]
    assert all(ctrl[k]==live[k] for k in ("valid","distinct","ack","direct"))
    return out


def evidence(a,i,k,raw,lives,ct,w):
    x=tuple(float(raw[k][name]) for name in FIELDS)
    l=lives[k]
    assert l["numerical"]==sha(x)
    assert l["initial"]==raw[k]["memory"]
    obs=(x,float(l["comparison"]),int(float(l.get("stale_drive",0))>0))
    v=drive(x,obs[1],w)
    assert abs(v-float(l["level"]))<1.e-8
    st,ref=ct["live"][k],ct["never"][k]
    p=dict(actor=a,seed=i,panel=k[2],event=k[3],j=k[4],draw=k[5],
           **dict(zip(FIELDS,x,strict=True)),match=obs[1],hold=obs[2],level=v,
           **{name:int(st[name]) for name in ("valid","distinct","ack")})
    assert all(st[name]==raw[k][name] for name in ("distinct","valid","ack"))
    assert int(l["look"])==int(st["look"])
    for t in ("never","always"):
        assert int(ct[t][k]["look"])==int(t=="always")
        s=grade(ct[t][k],ref,st)
        p.update({t+"_"+name:v for name,v in s.items()})
    assert p["never_correct"]==int(st["direct"])
    return obs,p

def replay():
    raw=index(inputs("marginaliar_records"))
    W=defaultdict(dict)
    for r in inputs("flyleaf_practice"):
        if r["mode"]=="early":
            j=int(r["coefficient"])
            assert j not in W[who(r)] and int(r["examples"])==336
            W[who(r)][j]=float(r["value"])
    for source,policy in (("flyleaf","early"),("flyleafr","ordered")):
        live=index(r for r in inputs(source+"_live") if int(r["restarted"]))
        controls=list(inputs(source+"_controls"))
        ct={mode:index(r for r in controls if int(r["restarted"]) and r["mode"]==label)
            for mode,label in (("live",policy),("never","never"),("always","always"))}
        assert all(set(t)==set(live) for t in ct.values())
        for i in (1,2,3):
            for a in ACTORS:
                heads=[k for k in sorted(live) if k[:2]==(a,i) and k[-1]==0]
                if not heads:
                    continue
                assert len(heads)==168 and set(x[2] for x in heads)=={"word","begin"}
                assert set(x[3] for x in heads)==set(EVENTS)
                assert set(x[4] for x in heads)==set(range(12))
                w=tuple(W[a,i][j] for j in range(16))
                entries=[]
                for h in heads:
                    keys=[(*h[:-1],d) for d in (0,1)]
                    signals,rows=zip(*(evidence(a,i,k,raw,live,ct,w) for k in keys))
                    comparison=pair(*rows)
                    for d,(k,r) in enumerate(zip(keys,rows,strict=True)):
                        for mode in ARMS:
                            look,y=alter(mode,signals[d],signals[1-d],w)
                            v=ct["always" if look else "never"][k]
                            chosen=ct["live"][k]
                            g=grade(v,ct["never"][k],chosen)
                            if mode in ("live","sham"):
                                assert g==grade(chosen,ct["never"][k],chosen)
                            r[mode+"_voltage"]=y
                            r.update({mode+"_"+name:u for name,u in g.items()})
                        entries.append(dict(source=source,**r,**comparison))
                totals=[]
                for name in (*EVENTS,"core","total"):
                    subset=[e for e in entries if name=="total" or
                            (e["event"] in CORE if name=="core" else e["event"]==name)]
                    assert len(subset)==48*(7 if name=="total" else 4 if name=="core" else 1)
                    for sel in ("all","paired"):
                        totals.extend(dict(source=source,actor=a,seed=i,
                              **rollup(subset,name,sel,m)) for m in ARMS)
                yield source,a,i,entries,totals


def build():
    cases=[]
    scores=[]
    for name,a,i,items,totals in replay():
        cases.extend(items)
        scores.extend(totals)
    assert cases
    parts={}
    for name,values,n in (("cases",cases,672),("results",scores,2000)):
        for j in range(0,len(values),n):
            tmp=values[j:j+n]
            import io
            f=io.StringIO()
            w=csv.DictWriter(f,fieldnames=list(tmp[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(tmp)
            raw=f.getvalue()
            assert len(raw.encode())<960000
            parts["misgiving_"+name+"_%02d.csv"%(1+j//n)]=raw
    return parts


def emit():
    for name,text in build().items():
        p=ROOT/name
        if not p.exists() or p.read_text(encoding="utf8")!=text:
            p.write_text(text,encoding="utf8",newline="\n")


def check():
    parts=build()
    assert set(parts)=={p.name for p in ROOT.glob("misgiving_*.csv")}
    for name,text in parts.items():
        assert text==(ROOT/name).read_text(encoding="utf8"),name
    print("MISGIVING",len(parts),"files verified")


if __name__=="__main__":
    if sys.argv[1:]==["--build"]:
        emit()
    check()
