"""CUEFRAME. Perform public paired comparisons without access to the private teaching states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cueframe_cases import pin,manifest,STYLES,CROSS,MODES
from loom_counts import rows,buckets
RAW=("runs","cells")
AXES=("last_go","last_wait","first_go","first_wait")
FLAGS=("positive_end","quiet_end","positive_start","quiet_start","last","first","joint",
       "both_last","both_first","recent","prior","unchanged","go_bias","quiet_bias","wrong_mode","signed")


def one(values):
    # Within each order the go and stop messages trade their two quoted clauses.
    r=[v[0]for v in values]
    assert len(r)==4 and set(r)<=set(range(4))
    a,b,c,d=r
    out=[a==0,b==1,c==0,d==1,r[:2]==[0,1],r[2:]==[0,1],r==[0,1,0,1],
         a==b,c==d,r==[0,1,1,0],r==[1,0,0,1],a==b==c==d,a==b==c==d==0,a==b==c==d==1,
         max(r)>=2,all(v[2]*(-1 if j%2 else 1)>1 for j,v in enumerate(values))]
    return dict(zip(FLAGS,map(int,out),strict=True))


def total(runs,cells):
    grouped=buckets(cells,"seed","arm","scenario")
    audits={};summary=[];shifts=[];actions=[]
    for run in runs:
        i=run["seed"]
        cases=manifest(i)
        assert run["deck"]==pin(cases)
        examples=[c for c in cells if c["seed"]==i]
        assert len(examples)==sum(map(len,cases.values()))*len(MODES)
        assert run["records"]==pin(examples)
        index={(r["mode"],r["family"],r["j"],r["early"],r["halt"]):r
                  for r in rows("opposed","helmsman")if r["seed"]==i}
        for a in MODES:
            for name in CROSS:
                data=grouped[i,a,name]
                pairs=[]
                for z,r in zip(cases[name],data,strict=True):
                    assert all(r[k]==v for k,v in z.items())
                    values=[[r[k+"_"+term]for term in ("decision","gap","lead")]for k in AXES]
                    if name=="held":
                        for j,v in enumerate(values):
                            ref=index[a,r["family"],r["j"],j//2,j%2]
                            assert v[:2]==[ref["choice"],ref["gap"]]
                    stats=one(values)
                    pairs.append(dict(r,**stats))
                    audits[i,a,name,r["family"],r["j"]]=stats
                for family in (*STYLES,"all"):
                    span=[x for x in pairs if family=="all"or x["family"]==family]
                    results={f:sum(x[f]for x in span)for f in FLAGS}
                    key=dict(seed=i,arm=a,scenario=name,family=family)
                    summary.append(dict(**key,n=len(span),distinct=len({x["messages"]for x in span}),
                              novel=len({x["stream"]for x in span}),bags=len({x["bag"]for x in span}),**results))
            for x,y in (("known","verbs"),("roles","held"),("known","roles"),("verbs","held"),("known","held")):
                span=[(audits[i,a,x,u["family"],u["j"]],audits[i,a,y,u["family"],u["j"]])for u in cases[x]]
                p=sum(m["joint"]for m,n in span);q=sum(n["joint"]for m,n in span)
                win=sum(n["joint"]and not m["joint"]for m,n in span)
                lose=sum(m["joint"]and not n["joint"]for m,n in span)
                assert q-p==win-lose
                shifts.append(dict(seed=i,arm=a,before=x,after=y,n=len(span),correct=p,later=q,
                                   gain=win,loss=lose,net=q-p))
            t={w["scenario"]:w for w in summary if w["seed"]==i and w["arm"]==a and w["family"]=="all"}
            v=t["practice"];k=t["known"];u=t["roles"];w=t["held"]
            actions.append(dict(seed=i,arm=a,seen=v["n"],last=v["last"],first=v["first"],
                  exact=v["joint"],recent=v["recent"],same=v["unchanged"],known=k["joint"],
                  verbs=t["verbs"]["joint"],roles=u["joint"],held=w["joint"],
                  fit_gap=int(4*v["joint"]<3*v["n"]),transfer_gap=int(k["joint"]-u["joint"]>=12)))
    return dict(summary=summary,shifts=shifts,diagnostics=actions)


def verify():
    t=total(**{k:list(rows(k,"cueframe"))for k in RAW})
    for k,v in t.items():assert list(rows(k,"cueframe"))==v,k
    for r in t["diagnostics"]:print("CUEFRAME",*r.values())


if __name__=="__main__":verify()
