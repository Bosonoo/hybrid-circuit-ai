"""R3FOCUS. No trained model is needed to verify the recorded comparisons."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from focus_exam import (CODE,OUT,TAGS,SALT,EXTRA,source,LAW,PARENTS,ARMS,load)
from focus_cell import acquire,ROWS,BANK
from mep_report import judge,parse,block,decode,write,table_row
from mep_exam import PAGES


def record(doc,fit,score,tables):
    primary,controls,clock,intervals,differences=tables
    by_arm={}
    tag=doc["tag"]
    seed=int(tag[2:])
    index=int(seed>=4)
    old=PARENTS[seed]
    assert doc["parent"]==old
    prior=load(OUT/old/(tag+"_test.json"))
    assert fit["model"]==prior["model"]==doc["body"]!=doc["model"]
    dictionary,degree,practice=acquire(tag)
    for name in ("degree","vocabulary","sentences"):
        assert doc["practice"][name]==practice[name]
    assert len(doc["latency_ns"])==95
    meta=dict(model=tag[:2],seed=seed)
    a,b,c=np.percentile(doc["latency_ns"],[50,95,99])/1.e6
    clock.append(dict(**meta,bytes=BANK*ROWS*4,parameters=fit["parameters"],
                   added_bytes=dictionary.nbytes+degree.nbytes+5*8,preparation=doc["practice"]["seconds"],
                   p50=a,p95=b,p99=c))
    worlds,challenge=score
    for s,w in worlds.items():
        page=doc["panels"][str(s)]
        assert set(page)==set(PAGES) and page["swapped"]==page["exchange"]
        for col in ("actions","letters","forced"):
            assert (decode(page["reset"][col],-1,3)[:,:2]==decode(page["away"][col],-1,3)[:,:2]).all()
        now={k:parse(page[k],v,k) for k,v in w.items()}
        before={k:parse(prior["panels"][str(s)][k],w[k],k) for k in ("away","fixed")}
        issues=judge(now)
        gained=(now["away"]["pair"]-before["away"]["pair"]).mean()*100
        loss=(before["fixed"]["accuracy"]-now["fixed"]["accuracy"]).mean()*100
        if gained<5:
            issues.append("gain_vs_parent")
        if loss>2:
            issues.append("fixed_loss")
        for key,obs in now.items():
            compact={q:val for q,val in obs.items() if q in now["fixed"]}
            info=dict(**meta,salt=s,style=key,variant="full")
            if key=="away":
                res=table_row(info,obs,intervals)
                primary.append(dict(**res,improvement=gained,fixed_loss=loss,passed=int(not issues),
                                    failed="|".join(issues)))
            if key in ("fixed","away"):
                by_arm[s,key]=obs
                compare(info,obs,before[key],"original",differences)
            controls.append(dict(**info,**{q:100*z.mean() for q,z in compact.items()}))
        check=dict(**meta,salt=s,style="away")
        for law in LAW:
            obs=parse(doc["controls"][law][str(s)],w["away"],"away")
            info=dict(**check,variant=law)
            table_row(info,obs,intervals)
            controls.append(dict(**info,**{q:100*obs[q].mean() for q in now["fixed"]}))
            compare(dict(**check,variant="full"),now["away"],obs,law,differences)
    for style,v in challenge.items():
        check=dict(**meta,salt=EXTRA[index],style=style)
        for variant in ("full",*LAW):
            rec=doc["panels"] if variant=="full" else doc["controls"][variant]
            obs=parse(rec[style],v,"away")
            info=dict(**check,variant=variant)
            table_row(info,obs,intervals)
            controls.append(dict(**info,**{q:100*obs[q].mean() for q in now["fixed"]}))
            if variant=="full":
                by_arm[EXTRA[index],style]=obs
            else:
                compare(dict(**check,variant="full"),by_arm[EXTRA[index],style],obs,variant,differences)
    return by_arm


def compare(meta,v,u,other,out):
    # Use one sampling unit for both opposite A pairs and every matched
    # treatment. Omit unrelated metadata in the numerical comparison.
    result={k:v[k]-u[k] for k in ("pair","accuracy","damage","missed","other")}
    table_row(dict(**meta,minus=other),result,out)


def grade(tags=TAGS,write_files=True):
    torch.set_num_threads(1)
    tables=([],[],[],[],[])
    for index in range(2):
        group=[tag for tag in tags if (int(tag[2:])>3)==index]
        if not group:
            continue
        worlds=source(index)
        saved={}
        for tag in group:
            seed=int(tag[2:])
            doc=load(OUT/CODE/(tag+"_test.json"))
            fit=load(OUT/PARENTS[seed]/(tag+"_fit.json"))
            assert tag==doc["tag"]==fit["tag"]
            saved[tag]=record(doc,fit,worlds,tables)
            print(tag,round(tables[0][-1]["pair"],2),tables[0][-1]["failed"],flush=True)
        for tag in group:
            f,a=tag[:2]
            seed=int(tag[2:])
            if a not in "CD":
                continue
            for b in ARMS:
                other=f+b+str(seed)
                if a==b or other not in saved:
                    continue
                for (s,k),obs in saved[tag].items():
                    compare(dict(model=tag[:2],seed=seed,salt=s,style=k,variant="full"),
                            obs,saved[other][s,k],b,tables[-1])
        del worlds
    if write_files:
        assert set(tags)==set(TAGS)
        for k,x in zip(("per_panel","controls","timing","intervals","differences"),tables,strict=True):
            write(OUT/CODE/(k+".csv"),x)
    return tables


if __name__=="__main__":
    grade()
