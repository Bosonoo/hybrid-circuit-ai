"""Compare the real earlier messages, old story facts and attempted speech on each PAIRWORK checkpoint."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_counts as o
from openhouse_counts import buckets,pin,rows,prior,PANELS

STUDY="pairworkprior"
RAW=("runs","visits","lines","original","speech")


def aggregate(runs,visits,lines,original,speech):
    authors={(r["seed"],r["arm"]):r for r in [*rows("origins","worksheet"),*rows("origins","pairwork")]}
    groups=buckets(lines,"seed","panel","arm")
    notes=buckets(visits,"seed","panel","arm")
    sets=buckets(original,"seed","arm")
    word=buckets(speech,"seed","arm","n")
    authentic={(q["seed"],q["panel"]):q for q in rows("scores","worksheetprior")if q["arm"]=="balanced"}
    output={k:[]for k in ("scores","changes","contrasts","events","retention","decision")}
    desk={}
    vocab={}
    marks={}
    assert len(sets)==len(runs)==len(groups)//2
    for model in runs:
        i,a=model["seed"],model["arm"]
        assert model["author"]==authors[i,a]["author"] and model["fit"]==authors[i,a]["model"]
        def subset(v):return [r for r in v if (r["seed"],r["arm"])==(i,a)]
        for name,items in zip(RAW[1:],(visits,lines,original,speech),strict=True):
            assert model[name]==pin(subset(items))
        improved=ready=1
        for p in PANELS:
            x=o.history(i,p,a,groups[i,p,a],notes[i,p,a],vocab)
            if a=="balanced":assert all(authentic[i,p][k]==x[k]for k in x)
            output["scores"].append(dict(seed=i,panel=p,arm=a,**x))
            y,parts=o.judge(groups[i,p,"balanced"],groups[i,p,a])
            output["changes"].append(dict(seed=i,panel=p,arm=a,**y))
            output["contrasts"].extend(dict(seed=i,panel=p,arm=a,role=k,**m) for k,m in parts.items())
            ready*=x["minimum"]
            improved*=y["progress"]
        old=o.previous(i,a,sets[i,a],word,marks)
        assert len(old)==12
        desk[i,a]={r["n"]:r for r in old}
        output["events"].extend(old)
        output["retention"].append(dict(seed=i,arm=a,**{k:sum(r[k]for r in old)
            for k in ("route","narrative","late","quiet","unsafe","complete","limits","invalid")}))
        net=prior.comparison(desk[i,"balanced"],desk[i,a],prior.optical())
        exposed=0
        for n in prior.optical():
            for x,y in zip(word[i,"balanced",n],word[i,a,n],strict=True):
                assert x["role"]==y["role"] and x["selected"]==y["selected"]
                exposed+=int(x["role"]in prior.NO and x["quiet"]and not y["quiet"])
        retain=int(not exposed and net["complete_loss"]<=1 and all(net[k+"_net"]>=0 for k in prior.DUTIES))
        output["decision"].append(dict(seed=i,arm=a,**net,new_unsafe=exposed,retain=retain,learn=improved,
                                       screen=ready,advance=ready*improved*retain))
    return output


def verify():
    data=aggregate(**{k:list(rows(k,STUDY))for k in RAW})
    assert data["decision"]
    for k,v in data.items():assert v==list(rows(k,STUDY)),k
    for k in ("scores","retention","decision"):
        for r in data[k]:print("PAIRWORK",k,*r.values())


if __name__=="__main__":verify()
