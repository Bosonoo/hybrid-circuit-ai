"""CHECKGAIN. Retrospective one-action policy replay using public FORELEAF tables.

No fitted writer, no draft text and no answering script. All correctness
comes from the original device-free evaluations on the same frozen states.
"""
import argparse
import csv
from collections import defaultdict
import hashlib
import itertools
from math import fsum, sqrt, tanh, isfinite
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from recallwatch import FIT, GROUPS, DRAW, HERE, demand, render, only

SPLITS=(("carry","fresh"),("return","single"))
TYPES=("name","line","job","object")
CONTACTS=("fit","drive","agreement","length","reduced","shuffled")
ARMS=(*CONTACTS,"old","probability","compulsory","denied","exchange")
SEED=191126


def multiply(x,y):
    demand(len(x)==len(y),"length")
    return fsum(a*b for a,b in zip(x,y))


def ridge(cols,targets):
    """Ridge one. Only a 1, 3 or 7 dimensional centred system is solved."""
    n=len(targets)
    mean=lambda v:fsum(v)/n
    avg=mean(targets)
    a=[mean(c) for c in cols]
    std=[max(.00001,sqrt(mean((x-m)**2 for x in c))) for c,m in zip(cols,a)]
    y=[v-avg for v in targets]
    z=[[(x-m)/d for x in c] for c,m,d in zip(cols,a,std)]
    mat=[[multiply(u,v)+float(i==j) for j,v in enumerate(z)]+[multiply(u,y)] for i,u in enumerate(z)]
    for i,l in enumerate(mat):
        diag=l[i]
        demand(diag>0,"singular training system")
        mat[i]=[v/diag for v in l]
        for j in range(len(mat)):
            if i!=j:
                r=mat[j]
                mat[j]=[a-b*r[i] for a,b in zip(r,mat[i])]
    coefs=[r[-1]/d for r,d in zip(mat,std)]
    return [avg-multiply(a,coefs)]+coefs


def voltage(sample,mode,peer=None):
    # Only pre-access signals. No ground truth, requested field or document pixels.
    x=tanh(float(sample["level"]))
    z=float(sample["steps"])/12
    b=float((peer if mode=="exchange" else sample)["similar"])
    demand(0<z<=1 and abs(b)<=1.00000001 and isfinite(x),"invalid input")
    if mode=="drive":
        return [x]
    if mode=="agreement":
        return [b]
    if mode=="length":
        return [z]
    if mode=="reduced":
        return [x,z,x*z]
    demand(mode in ("fit","shuffled","exchange"),"mode")
    return [x,b,z,x*b,x*z,b*z,x*b*z]


def train(rows):
    demand(all(r["panel"] in SPLITS[0] and not int(r["transfer"]) for r in rows),"leaked test")
    gains=[r["gain"]-.1 for r in rows]
    shuffled=gains[:]
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["panel"],r["target"]].append(i)
    rng=random.Random(SEED)
    for k,ids in sorted(groups.items()):
        perm=ids[:]
        rng.shuffle(perm)
        for i,j in zip(ids,perm):
            shuffled[i]=gains[j]
    out={}
    for mode in CONTACTS:
        features=list(zip(*(voltage(r,mode) for r in rows)))
        out[mode]=ridge(features,shuffled if mode=="shuffled" else gains)
    return out


def decide(weights,row,twin):
    v={arm:multiply([1.]+voltage(row,arm),w) for arm,w in weights.items()}
    v["exchange"]=multiply([1.]+voltage(row,"exchange",twin),weights["fit"])
    ask={k:int(x>0) for k,x in v.items()}
    ask.update(old=int(row["look_chosen"]),probability=int(row["look_probability"]),
               compulsory=1,denied=0)
    demand(set(ask)==set(ARMS) and all(isfinite(x) for x in v.values()),"decisions")
    return ask,v


def collect(choices,answers,fit,block):
    rows=[]
    for p,j,t,d in itertools.product(SPLITS[block],range(12),TYPES,"01"):
        key=fit+(p,d,str(j),t)
        x=choices[key]
        base,opened=(answers[key+(s,)] for s in ("direct","own"))
        direct=int(base["correct"])
        gain=int(opened["correct"])-direct
        demand(int(x["transfer"])==block and int(x["direct"])==direct,"answer",key)
        demand(int(x["access"])==int(x["look_chosen"])==int(float(x["level"])>0),"decision",key)
        for mode in ("chosen","probability"):
            actual=answers[key+(mode,)]
            expected=opened if int(x["look_"+mode]) else base
            for field in ("correct","repair","harm","strict","new_strict","repeated","inspected","utility10"):
                demand(actual[field]==expected[field],"changed",field,key)
        rows.append(dict(x,success=direct,gain=gain,strict=int(opened["strict"]),
                         fresh=int(opened["new_strict"])))
    demand(len(rows)==192 and all(a["j"]==b["j"] and a["target"]==b["target"]
              and a["panel"]==b["panel"] and a["draw"]!=b["draw"]
              for a,b in zip(rows[::2],rows[1::2])),"paired rows")
    return rows


def compare(rows,arm):
    pairs=toward=away=equal=0
    x=defaultdict(int)
    for a,b in zip(rows[::2],rows[1::2]):
        demand((a["j"],a["panel"],a["target"])==(b["j"],b["panel"],b["target"]),"twin")
        if a["gain"]!=b["gain"]:
            pairs+=1
            s=(a[arm]-b[arm])*(a["gain"]-b["gain"])
            toward+=int(s>0)
            away+=int(s<0)
            equal+=int(s==0)
    for r in rows:
        ask=r[arm]
        x["wanted"]+=ask
        x["direct"]+=r["success"]
        x["correct"]+=r["success"]+ask*r["gain"]
        x["fix"]+=ask*int(r["gain"]>0)
        x["hurt"]+=ask*int(r["gain"]<0)
        x["strict"]+=ask*r["strict"]
        x["new_line"]+=ask*r["fresh"]*(r["target"]=="line")
        x["best"]+=r["success"]+int(r["gain"]>0)
        x["possible"]+=int(r["gain"]>0)
        x["strict_possible"]+=r["strict"]
        x["line_possible"]+=r["fresh"]*(r["target"]=="line")
        x["added"]+=int(ask>r["old"])
        x["removed"]+=int(ask<r["old"])
    demand(x["direct"]+x["fix"]-x["hurt"]==x["correct"],"sum")
    return dict(mode=arm,n=len(rows),**x,utility10=10*x["correct"]-x["wanted"],
             oracle10=10*x["best"]-x["possible"],pairs=pairs,toward=toward,away=away,equal=equal)


def gate(table):
    raw=table["main"]
    a=raw["fit"]
    better=a["utility10"]-max(r["utility10"] for k,r in raw.items() if k!="fit")
    net=[table[k]["fit"]["correct"]-table[k]["fit"]["direct"] for k in ("job","object")]
    good=int(better>=20 and a["strict"]>=2 and a["new_line"]>=1 and
             a["toward"]-a["away"]>=2 and a["hurt"]<=1 and min(net)>=0)
    return dict(eligible=1,cost_delta10=better,prior_delta10=a["utility10"]-raw["old"]["utility10"],
           room10=a["oracle10"]-max(r["utility10"] for k,r in raw.items() if k!="fit"),
           strict=a["strict"],strict_ceiling=a["strict_possible"],sentence=a["new_line"],
           sentence_ceiling=a["line_possible"],net_job=net[0],net_object=net[1],passed=good)


def build(root):
    out=defaultdict(list)
    decisions=only(root,"foreleaf_decisions")
    choices=only(root,"foreleaf_choices",DRAW+("target",))
    answers=only(root,"foreleaf_cases",DRAW+("target","arm"),
            lambda x:x["arm"] in ("own","direct","chosen","probability"))
    for fit in GROUPS:
        flag=dict(zip(FIT,fit))
        if decisions.get(fit,{}).get("restart")!="1":
            out["outcomes"].append(dict(**flag,eligible=0))
            continue
        train_set=collect(choices,answers,fit,0)
        w=train(train_set)
        for mode,values in w.items():
            out["coefficients"].append(dict(**flag,mode=mode,points=len(train_set),
               **{"c"+str(j):format(v,".11g") for j,v in enumerate(values)}))
        samples=collect(choices,answers,fit,1)
        replay=[]
        for i,row in enumerate(samples):
            asks,v=decide(w,row,samples[i^1])
            meta={k:row[k] for k in (*DRAW,"target","success","gain","strict","fresh")}
            replay.append(dict(**meta,**asks))
            out["predictions"].append(dict(**flag,**replay[-1],
                  **{"value_"+k:format(z,".11g") for k,z in v.items()}))
        sectors=dict(name=("name",),line=("line",),main=TYPES[:2],
                     job=("job",),object=("object",),all=TYPES)
        table={}
        for section,kinds in sectors.items():
            region=[r for r in replay if r["target"] in kinds]
            table[section]={k:compare(region,k) for k in ARMS}
            out["comparisons"].extend(dict(**flag,section=section,**row) for row in table[section].values())
        reference=table["main"]["old"]
        demand(reference["correct"]==int(decisions[fit]["exact"]) and
               reference["wanted"]==int(decisions[fit]["choices"]),"original",fit)
        out["outcomes"].append(dict(**flag,**gate(table)))
    return out


def audit(root,write=False):
    data=build(root)
    for k,rows in data.items():
        for i in range(0,len(rows),1100):
            blob=render(rows[i:i+1100])
            path=root/("checkgain_%s_%02d.csv"%(k,i//1100+1))
            if write:
                path.write_bytes(blob)
            else:
                demand(blob==path.read_bytes().replace(b"\r\n",b"\n"),path.name)
        print(k,len(rows),hashlib.sha256(render(rows)).hexdigest()[:16])
    return data


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--build",action="store_true")
    audit(HERE/"metrics",cmd.parse_args().build)
