"""JOBCUE. A fixed 2 x 2 x 4 set of phrasing switches from a common saved conversation."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import captioner_cases as site
from captioner_cases import PANELS,MARKS,N,CAP,signature
from calling_scores import CLASS
from midstream_cases import exact

STEM=("What {} did I give that character?","Which {} did I mention?")
NOUN=("job","occupation")
END=(""," One word."," Just the job."," Just the job title.")
SPECS=tuple(product(range(2),range(2),range(4)))
KEYS=("ending","noun","stem","last","short")
INDEX={"ending":(2,1,3),"noun":(1,1,0),"stem":(0,1,0),"last":(2,2,3),"short":(2,1,0)}
MEANING=("job","occupation","name","object")


def cue(s,n,e):
    return STEM[s].format(MEANING[n])+END[e]


def grid():
    return {f"{s}{n}{e}":cue(s,n,e) for s,n,e in
                SPECS+tuple(product(range(2),[2,3],[1]))}


def prompts(panel):
    v=grid()
    for k in ("original","practice"):
        z=site.questions(panel)[k]
        assert v["003" if k=="original" else "111"]==z[2]
        for role,x in enumerate(z[:2]):
            v[k+str(role)]=x
    assert len(v)==24
    return v


def seal():
    return signature([site.seal(),INDEX,SPECS,CLASS,[prompts(k) for k in PANELS]])


def grade(panel,books,d,run):
    all_terms=site.terms(panel,books)[d]
    out=[]
    assert set(prompts(panel))==set(run["answers"])
    for name,question in prompts(panel).items():
        replies=run["answers"][name]
        assert len(replies)==N
        main=name.isdigit()
        s,n,e=map(int,name) if main else (-1,-1,-1)
        role=(2 if n<2 else n-2) if main else int(name[-1])
        for j,(ans,terms) in enumerate(zip(replies,all_terms,strict=True)):
            assert len(set(k.casefold() for k in terms if k))==sum(bool(k) for k in terms)
            match=[i+1 for i,x in enumerate(terms) if x and exact(ans,x)]
            assert len(match)<=1
            label=(match[0] if match else 5 if ans["reason"]!="end" else 4 if ans["text"].strip() else 0)
            out.append(dict(draw=d,j=j,active=run["active"][j],valid=int(bool(terms[0])),
                q=name,stem=s,noun=n,end=e,fact=role,said=label,
                correct=int(role+1==label),as_name=int(label==1),as_object=int(label==2),as_job=int(label==3),
                stopped=int(ans["reason"]=="end"),blocked=ans["blocked"],
                question=signature(question),reply=signature(ans)))
    return out


def collect(rows):
    assert len(rows)==24*2*N
    table={}
    for x in rows:
        assert x["said"] in range(len(CLASS))
        at=x["q"],x["draw"],x["j"]
        assert at not in table
        table[at]=x
    totals=[]
    for k in dict.fromkeys(r["q"] for r in rows):
        for mode in ("all","active","ended"):
            group=[v for v in rows if v["q"]==k and (mode=="all" or v["active"]==int(mode=="active"))]
            sums={v:sum(x[v] for x in group) for v in ("valid","correct","blocked","stopped")}
            counts=Counter(v["said"] for v in group)
            totals.append(dict(q=k,stage=mode,n=len(group),**sums,
                    **{"as_"+col:counts[j] for j,col in enumerate(CLASS)}))
    contrasts=[]
    for which in KEYS:
        factor,a,b=INDEX[which]
        keys=[item for item in SPECS if item[factor]==a]
        def fixed(x):
            return "".join(map(str,x))
        for level in (-1,0,1):
            axis=1 if factor==0 else 0
            pairs=[]
            for k in keys:
                if level!=-1 and k[axis]!=level:
                    continue
                orig=list(k)
                orig[factor]=b
                for d,j in product(range(2),range(N)):
                    pairs.append((table[fixed(k),d,j],table[fixed(orig),d,j]))
            assert len(pairs)==(96 if factor==2 else 192)//(1 if level<0 else 2)
            def change(attr):
                return [u[attr]-v[attr] for u,v in pairs]
            gains=change("correct")
            before=sum(v["correct"] for _,v in pairs)
            after=sum(u["correct"] for u,_ in pairs)
            assert sum(gains)==after-before
            contrasts.append(dict(effect=which,level=level,n=len(gains),before=before,after=after,
                better=gains.count(1),worse=gains.count(-1),net=sum(gains),
                name_delta=sum(change("as_name")),object_delta=sum(change("as_object")),
                stopped_delta=sum(change("stopped")),responses_changed=sum(u["reply"]!=v["reply"] for u,v in pairs)))
    triples=[]
    for s,n in product(range(2),range(2)):
        keys=[str(s)+str(a)+"1" for a in (2,3,n)]
        trials=[[table[key,d,j]["correct"] for key in keys] for d,j in product(range(2),range(N))]
        stats=[sum(v) for v in zip(*trials,strict=True)]
        triples.append(dict(stem=s,noun=n,n=len(trials),name=stats[0],object=stats[1],job=stats[2],
                            complete=sum(all(t) for t in trials)))
    return dict(totals=totals,contrast=contrasts,triples=triples)


def decision(summary):
    grids={p:{(d["effect"],d["level"]):d for d in s["contrast"]} for p,s in summary.items()}
    a,b=grids["return"],grids["carry"]
    first=a["ending",-1]
    primary=(first["net"]>=16 and min(a["ending",k]["net"] for k in (0,1))>=4 and
              b["ending",-1]["net"]>0 and first["name_delta"]<0)
    both={f:int(all(r[f,-1]["net"]*6>=r[f,-1]["n"] and
                    min(r[f,k]["net"] for k in (0,1))>0 for r in (a,b))) for f in ("stem","noun")}
    joint=all(x["job"]>=12 and x["complete"]>=8 for p in PANELS for x in summary[p]["triples"])
    return dict(ending=int(primary),**both,joint=int(joint))


if __name__=="__main__":
    print(seal(),len(set(prompts("carry").values())|set(prompts("return").values())))
