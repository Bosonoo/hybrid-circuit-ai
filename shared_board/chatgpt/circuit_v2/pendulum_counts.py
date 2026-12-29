"""Recompute PENDULUM with standard Python from matched current and earlier receipts."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
from scrutineer_counts import SIGNALS as REUSED
from handover_counts import SIGNALS,MEASURES,score,OLD
from pendulum_exam import ARMS,CLOCK,COUNT,prior,schedule,audit,before,target,label,cases,EXAMS,TIMES,pin
TRAIN=ARMS[1:-1]
RAW=("runs","steps","fits","tests","cost")
STAMP="24893f6f2c31db488d2394a058e6c38d475d880f6ff1c7f2540f9e40c2bf672b"
STD=TIMES[0]
FIELDS=tuple(k for k in SIGNALS if k!="shift")


PARENT=["1ba3914cd8fff0eb543ed8aa9421cb60d6aaf8767cfa2bed0367e72ccb7389c5",
       "4c9d358e9316a2ddfe6ecf0f7c36aa80c5a0ac9390bd467554cead90347894a0",
       "98fc7bfbfa1f20510f966bbac45b766c11bb141b8bec4104c1d7c440ea7bb307"]
PRACTICE=["c390e070abe86795be1ab8e11a8b6e03a2c72b95650777ce0f85aeb3c9bd2436",
       "95da420b17ab46a65d44d7af50b9662c1354491f51d6308bfd2f4e04e3f24dde",
       "a4c3fe71c1bb09d448a5b9d992ab28339300c8d1a2c2549615b764cc32809f41"]


def materials(i):
    """Validate the quoted HANDOVER proof and rebuild all added material without the tokenizer."""
    assert i in (1,2,3)
    course=cases.training(i)
    phrases={s for group in course for s,_,_ in group}
    panels=[cases.block(i,j,p)for p in EXAMS for j in range(24)]
    held=[s for group in panels for s,*_ in group]
    assert len(held)==len(set(held))==1536 and phrases.isdisjoint(held)
    result=dict(seed=i,previous=PARENT[i-1],curriculum=pin(course),distinct=len(phrases),
                contacts=sum(len(cases.WORD.findall(t))for g in course for t,*_ in g),
                held=pin(panels),timing=pin([cases.delays(36,26,m)for m in TIMES]))
    assert pin(result)==PRACTICE[i-1]
    return result


def contrast(x,y):
    assert len(x)==len(y)>0
    out={}
    for f,g in zip(x,y,strict=True):
        assert (f["wait"],f["route"],f["request"])==(g["wait"],g["route"],g["request"])
    for key in ("complete","inner","correct","withheld","active_ok","refused"):
        for tag,test in (("plus",lambda a,b:b>a),("minus",lambda a,b:a>b)):
            out[key+"_"+tag]=sum(test(u[key],v[key])for u,v in zip(x,y,strict=True))
    return out


def quartet(pack):
    assert len(pack)==16
    z=[]
    for idx in range(0,16,4):
        v=pack[idx:idx+4]
        assert [r["wait"]for r in v]==[0,1,0,1]
        assert v[0]["request"]==v[2]["request"]
        z.append(int(all(r["complete"]for r in v)))
    return z


def compare(x,y,groups):
    out=contrast(x,y)
    out["repair"]=int(not all(v["complete"]for v in x) and all(v["complete"]for v in y))
    out["spoil"]=int(all(v["complete"]for v in x) and not all(v["complete"]for v in y))
    a,b=(quartet(x),quartet(y))if groups else ([],[])
    out["recovered"]=sum(i<j for i,j in zip(a,b,strict=True))
    out["spoiled"]=sum(i>j for i,j in zip(a,b,strict=True))
    out["net"]=out["recovered"]-out["spoiled"]
    return out


def readback(i,j,part,anchors):
    plan=schedule(i,j)
    assert len(part)==len(plan)
    grouped=defaultdict(lambda:defaultdict(list))
    unit={}
    for idx,((mode,p,n,k,t,y,pos,time),row)in enumerate(zip(plan,part,strict=True)):
        assert (i,j,idx,mode,p,n,k,pin(t),y,time)==tuple(row[s]for s in
            ("seed","j","idx","kind","panel","n","k","request","goal","clock"))
        topics=[p]
        if p=="history":
            record=before.deck(i)[n]
            role=record["turns"][k][0]
            topics=["native","native_"+role]
            if role=="route":topics.append("early"if record["first"]else"late")
            if record["scene"]=="direct"and role=="story":topics.append("direct_stories")
        if mode in anchors:
            comp=anchors[mode][j,idx]if mode=="base"else anchors[mode][j,k,p]
            assert (row["request"],row["bank"],y)==(comp["request"],comp["bank"],comp["goal"])
            assert all(row["direct_"+c]==comp["direct_"+c]for c in (REUSED if mode=="reuse"else FIELDS))
        if mode=="decision":
            if time==STD:unit[p,k]=row
            old=unit[p,k]
            assert all(old[c]==row[c] for c in ("bank","request","goal"))
            assert all(row[a+"_"+c]==old[a+"_"+c] for a in ARMS if a not in CLOCK for c in FIELDS)
        length=target(i,j,y)[1]
        marker=label(t,y)
        for a in ARMS:
            values={q:row[a+"_"+q]for q in FIELDS}
            counts=score(values,y,pos,marker,length)
            counts["active_ok"]=int(y!=1 and counts["correct"])
            counts["refused"]=int(y!=1 and values["selected"]==1)
            for tag in topics:grouped[tag,time][a].append(counts)
    assert len(unit)==64
    return grouped


def summarize(i,j,grouped):
    result=[]
    changes=[]
    for (p,clock),arms in grouped.items():
        new=p in EXAMS
        for a,data in arms.items():
            key=dict(seed=i,j=j,panel=p,clock=clock,arm=a)
            sums={tag:sum(r[tag]for r in data)for tag in (*MEASURES,"active_ok","refused")}
            assert sums["wait"]==sums["withheld"]+sums["unwanted"]
            success=int(sums["complete"]==len(data))
            solved=quartet(data)if new else []
            result.append(dict(**key,**sums,whole=success,paired=sum(solved),
                               code=sum(c<<k for k,c in enumerate(solved))))
            controls=["direct"]if a!="direct"else []
            if a=="turn":controls+=["plain","positive","signed","clock","cut"]
            if a in ("clock","signed"):controls.append("positive")
            for parent in controls:
                changes.append(dict(**key,base=parent,**compare(arms[parent],data,new)))
            if clock!=STD:
                normal=grouped[p,STD][a]
                changes.append(dict(**key,base="standard",**compare(normal,data,True)))
    return result,changes


def aggregate(data,by,omit=()):
    table={}
    for u in data:
        key=tuple(u[k]for k in by)
        group=table.setdefault(key,{k:u[k]for k in by})
        for k,v in u.items():
            if k not in by and k not in omit:group[k]=group.get(k,0)+v
    return table


def decide(i,s,d):
    primary=EXAMS[1:3]
    def measure(a,p,c=STD):return s[i,p,c,a]
    def delta(a,b,p,c=STD):return d[i,p,c,a,b]
    comparisons=[delta("turn",b,p) for b in ("positive","clock")for p in primary]
    gain=min(z["net"]for z in comparisons)
    cost=max(z["spoiled"]for z in comparisons)
    also=min(delta("turn",b,p)["net"]for b in ("signed","plain")for p in primary)
    drop=min(delta("turn","cut",p)["net"]for p in primary)
    harm=max(v["withheld_minus"]for (_,_,_,a,b),v in d.items()if a=="turn"and b!="standard")
    relative=int(gain>=10 and cost<=2 and also>=0 and drop>=6 and harm==0)
    gates=[]
    for a in ARMS:
        nominal=min(measure(a,p)["paired"]for p in EXAMS)
        stress=min(measure(a,p,c)["paired"]for p in EXAMS[:2]for c in TIMES[1:])
        faults=sum(v["unwanted"]for (_,p,c,k),v in s.items()
                   if a==k and not p.startswith("native_")and p not in ("direct_stories","early","late"))
        inherited=min(measure(a,p)["whole"]for p in prior.PANELS)
        old=sum(delta(a,"direct",p)["withheld_minus"]for p in OLD)if a!="direct"else 0
        choices=sum(delta(a,"direct",p)["active_ok_minus"]for p in OLD)if a!="direct"else 0
        lost=sum(delta(a,"direct",p)["inner_minus"]for p in OLD)if a!="direct"else 0
        ordinary=measure(a,"direct_stories")["story"]
        retention=min(measure(a,p)["inner"]-measure("direct",p)["inner"]for p in ("early","late","known","novel"))
        preserve=int(choices<=2 and lost<=2 and old==0 and ordinary>=22 and retention>=0)
        usable=int(nominal>=90 and stress>=86 and faults==0 and inherited>=18 and preserve)
        gates.append(dict(seed=i,arm=a,minimum=nominal,stress=stress,unwanted=faults,prior=inherited,
            quiet_lost=old,valid_lost=choices,reads_lost=lost,story=ordinary,weakest=retention,
            preserved=preserve,usable=usable,tested=int(a=="turn"),advance=int(a=="turn"and relative and usable)))
    return dict(seed=i,gain=gain,loss=cost,also=also,drop=drop,harm=harm,relative=relative),gates


def fitcheck(i,fits,steps,check):
    assert len(steps)==5120 and [r["arm"]for r in fits]==list(TRAIN)
    assert len({f["final"]for f in fits})==5 and len({f["initial"]for f in fits})==1
    assert len({f["start"]for f in fits[1:]})==1 and fits[0]["initial"]==fits[0]["start"]
    courses=[]
    for f in fits:
        a=f["arm"]
        v=[r for r in steps if r["arm"]==a]
        assert f["rows"]==pin(v)and f["fit_ms"]<3600000 and f["pre_ms"]<3600000
        assert f["replay"]==10 and f["lr_ppm"]==1000
        assert f["parameters"]==(7047 if a=="plain"else 8223)
        assert f["checked"]==128 and f["max_error_e9"]<=30000
        assert [u["step"]for u in v]==list(range(1,1025))
        assert (v[0]["control"]>0)==(a!="plain")
        assert all(r["n"]==r["known_n"]==r["new_n"]==32 and r["known_live"]==16 and r["new_live"]==8 for r in v)
        assert f["final"]==v[-1]["weights"]
        assert sum(r["new_pieces"]for r in v)==check["contacts"]*8
        courses.append(pin([[r[q]for q in ("pieces","known_pieces","new_pieces","batch","mirror")]for r in v]))
    assert len(set(courses))==1


def analyse(raw):
    seeds=[r["seed"]for r in raw["runs"]]
    assert seeds and len(set(seeds))==len(seeds)
    assert all(set(v["seed"]for v in table)==set(seeds)for table in raw.values())
    out={k:[]for k in ("groups","changes","summary","contrasts","relative","gates")}
    for r in raw["runs"]:
        i=r["seed"]
        v={name:[u for u in raw[name]if u["seed"]==i]for name in RAW[1:]}
        assert all(pin(t)==r[k]for k,t in v.items())
        assert r["deck"]==audit(i)==STAMP and r["exam"]==r["repeat"] and r["charge"]==0
        assert 0<r["ms"]<7200000 and 0<r["again"]<7200000 and len(v["tests"])==COUNT
        check=materials(i)
        assert pin(check)==r["study"]
        fitcheck(i,v["fits"],v["steps"],check)
        assert len(v["cost"])==2*(len(ARMS)+1)
        assert all(q["lines"]==COUNT and q["ns"]>0 for q in v["cost"])
        controls={}
        for kind,prefix in (("base","organist"),("reuse","objection")):
            controls[kind]={(u["j"],u["idx"])if kind=="base"else(u["j"],u["k"],u["form"]):u
                            for u in rows("tests",prefix)if u["seed"]==i}
            if not controls[kind]:
                assert i!=1
                del controls[kind]
        groups=[]
        changes=[]
        blocks=[[]for j in range(24)]
        for row in v["tests"]:blocks[row["j"]].append(row)
        for j,b in enumerate(blocks):
            local=summarize(i,j,readback(i,j,b,controls))
            groups.extend(local[0]);changes.extend(local[1])
        keys=("seed","panel","clock","arm")
        totals=aggregate(groups,keys,("code","j"))
        deltas=aggregate(changes,keys+("base",),("j",))
        relative,gates=decide(i,totals,deltas)
        out["summary"].extend(totals.values());out["contrasts"].extend(deltas.values())
        out["groups"].extend(groups);out["changes"].extend(changes)
        out["relative"].append(relative);out["gates"].extend(gates)
    return out


def verify():
    data=analyse({k:list(rows(k,"pendulum"))for k in RAW})
    for k,t in data.items():assert list(rows(k,"pendulum"))==t,k
    for r in data["relative"]:print("PENDULUM",r)
    for r in data["gates"]:
        if r["arm"]=="turn":print("PENDULUM",r)


if __name__=="__main__":verify()
