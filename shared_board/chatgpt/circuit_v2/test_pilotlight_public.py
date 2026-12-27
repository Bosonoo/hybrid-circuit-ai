"""PILOTLIGHT. Independent reconstruction using synthetic structure and public numbers."""
from pathlib import Path
import csv,sys,math,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilotlight_cases as c
from pilotlight_read import GROUPS,HISTORIES,SIGNALS
ROOT=Path(__file__).parent/"metrics"
STEPS=range(12)
BOTH=(0,1)


def classify(row,what):
    if what=="guided":
        x,y=map(float,(row["logp"],row["alternative"]))
        return "actor"if x>y+1e-6 else "rival"if y>x+1e-6 else "other"
    if what=="piece":
        d=float(row["margin"])
        return "actor"if d>1e-6 else "rival"if d< -1e-6 else "other"
    assert row[what]in ("actor","rival","other")
    return row[what]


def pairs(z):
    return {j for j in STEPS if all((j,k)in z for k in BOTH)}


def measure(q,base,what):
    assert q.keys()==base.keys()=={(j,k)for j in STEPS for k in BOTH}
    ok={v for v,row in q.items()if classify(row,what)=="actor"}
    wrong={v for v,row in q.items()if classify(row,what)=="rival"}
    prior={v for v,row in base.items()if classify(row,what)=="actor"}
    diff=len(pairs(ok))-len(pairs(prior))
    active=bool(len(pairs(prior))>=6 and len(pairs(wrong)&pairs(prior))*2>=len(pairs(prior)))
    return dict(hit=len(ok),wrong=len(wrong),other=24-len(ok)-len(wrong),pairs=len(pairs(ok)),
        both_rivals=len(pairs(wrong)),repairs=len(ok-prior),spoils=len(prior-ok),net_pairs=diff,
        eligible=len(pairs(prior)),whole_flips=len(pairs(wrong)&pairs(prior)),donor_gate=int(active),
        raised_gate=int(diff>=3 and len(prior-ok)<=2))


def summarize(rows,seeds):
    results=[]
    for i in seeds:
        for task in c.KINDS:
            tail=[v for v in rows if int(v["seed"])==i and v["panel"]==task]
            assert len(tail)==sum(24*len(c.positions(age)) for age in c.CLOCKS)
            for age in c.CLOCKS:
                def cohort(mode):
                    q=[v for v in tail if v["age"]==age and v["mode"]==mode]
                    assert len(q)==24
                    return {(int(v["j"]),int(v["z"])):v for v in q}
                base=cohort("bare")
                for mode in c.positions(age):
                    q=cohort(mode)
                    for (j,z),v in q.items():
                        assert all(math.isfinite(float(v[k]))for k in ("margin","logp","alternative","prob"))
                        assert 1<=int(v["rank"])<=4096 and float(v["logp"])<=0 and float(v["alternative"])<=0
                        assert 0<=float(v["prob"])<=1 and min(int(v[n])for n in ("actor_pieces","rival_pieces"))>int(v["branch"])>=0
                        if mode in ("sham","donor"):
                            other=base[j,1-z if mode=="donor"else z]
                            assert all(v[k]==other[k]for k in ("raw","origin","after","steps"))
                            assert all(v[k]==other[k]for k in ("word","ask","logp","margin"))if mode=="sham"else (
                                v["logp"]==other["alternative"]and float(v["margin"])==-float(other["margin"]))
                    info=dict(seed=i,panel=task,age=age,mode=mode)
                    for k in ("probe","word","ask","piece","guided"):
                        for key,n in measure(q,base,k).items():
                            if key=="donor_gate" and mode not in GROUPS:continue
                            if key=="raised_gate" and mode!="raise":continue
                            info[k+"_"+key]=n
                    info["gap"]=info["ask_pairs"]-info["word_pairs"]
                    fixed=age=="long"and task=="known"and mode=="bare"
                    info["expression"]=int(fixed and info["gap"]>=3)
                    info["useful"]=int(age=="long"and task=="known"and info.get("word_raised_gate",0))
                    info["median_rank"]=statistics.median(int(v["rank"])for v in q.values())
                    info["advantage_milli"]=round(1000*statistics.median(
                        float(v["logp"])-float(v["alternative"])for v in q.values()))
                    info["branch_gain_milli"]=round(1000*statistics.median(float(v["margin"])for v in q.values()))
                    results.append(info)
    assert len(rows)==len(results)*24
    columns=list(dict.fromkeys(k for z in results for k in z))
    return [{k:x.get(k,"")for k in columns}for x in results]


def load(tbl):
    rows=[]
    for f in sorted(ROOT.glob(f"pilotlight_{tbl}_*.csv")):
        with f.open(newline="",encoding="utf-8")as a:rows.extend(csv.DictReader(a))
    return rows


def audit():
    assert c.check(c.examples())==HISTORIES
    runs=load("runs")
    seeds=[int(r["seed"])for r in runs]
    assert seeds and len(set(seeds))==len(seeds)
    for r in runs:
        assert r["course"]==HISTORIES and r["signals"]==SIGNALS and int(r["peak"])<=13*2**29
        assert float(r["temperature"])<86 and int(r["ticks"])>0 and int(r["duration_ok"])==1
    data=load("observations")
    actual=summarize(data,seeds)
    assert load("results")==[{k:str(v)for k,v in row.items()}for row in actual]
    dist=load("differences")
    keys={(int(v["seed"]),v["panel"],v["point"],int(v["j"])):v for v in dist}
    assert len(dist)==len(keys)==len(seeds)*4*4*12
    for (i,k,age,j),v in keys.items():
        ref=keys[i,k,"request",j]
        assert all(v[m+"_memory"]==ref[m+"_memory"]for m in ("rivet","rolling","request"))
        level=float(v["level"])
        assert 0<level<=1 and (age!="long"or level<.001)
    print("PILOTLIGHT",seeds,len(actual),"paired blocks",len(data),"conditional trials rechecked")


if __name__=="__main__":audit()
