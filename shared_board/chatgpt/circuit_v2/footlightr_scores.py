"""FOOTLIGHTR. Join each fixed-mixture control and the corresponding prior choice."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import footlightr_order as f
from footlight_scores import check
from footlight_run import digest
from footlightr_run import r


def emit():
    h=report.DATA.resolve()
    get=lambda p:report.read(p.relative_to(h))
    data=defaultdict(list)
    attempt=h/"v2footlightr1"/"settings.json"
    if attempt.exists():
        fail=get(attempt)
        assert fail["seed"]==1 and fail["numeric"]==48 and not (attempt.parent/"result.json").exists()
        data["stopped"].append(dict(seed=1,setup=digest(attempt),status="arithmetic",fits=4,
          grade=0,query=48,checks=6288,beyond=2,maximum=.0000134781,
          lesson=fail["lesson"],rows=fail["practice"],steps=fail["steps"],rate=fail["lr"]))
    for i in (1,2,3):
        p=h/("v2footlightrorder"+str(i))
        if not (p/"result.json").exists():continue
        q=h/("v2footlight"+str(i))
        base=get(q/"result.json")["arms"]
        cfg=get(p/"settings.json")
        setup=digest(p/"settings.json")
        assert cfg["files"]==f.config()and cfg["seed"]==i
        assert cfg["before"]==digest(q/"restart.json") and cfg["cases"]==get(q/"settings.json")["held"]
        course,words,_=r.old.contacts(h,i)
        assert r.signature(f.lessons(course,words))==cfg["lesson"]
        record=get(p/"result.json")
        assert record["settings"]==setup
        result=digest(p/"result.json")
        replay=int((p/"restart.json").exists())
        if replay:assert get(p/"restart.json")==dict(result=result,settings=setup)
        table={}
        for fam in f.ARMS:
            for method in ("aligned","scramble"):
                out=record["arms"][fam+"_"+method]
                assert out["model"]==base[fam]["learned"]and len(out["steps"])==f.STEPS
                key=dict(seed=i,family=fam,method=method)
                data["fits"].append(dict(**key,model=out["model"],drives=out["drives"],
                     exam=cfg["cases"],lesson=cfg["lesson"],setup=setup,result=result,
                     parameters=cfg["numeric"],rate=cfg["lr"],batch=cfg["batch"],
                     rows=cfg["practice"],distinct=cfg["distinct"],replay=replay))
                for s in out["steps"]:data["steps"].append(dict(**key,**s))
                for kind,row in zip(r.TOPICS,out["query"],strict=True):
                    assert len(row)==16 and abs(sum(row)-1.)<1.e-6 and min(row)>=0
                    data["query"].append(dict(**key,task=kind,**{"v"+str(k):v for k,v in enumerate(row)}))
                for panel in r.PANELS:
                    ref=np.array([[words.index(w)for w in z]for _,_,z in r.situations(panel)]).reshape(-1,4,3)
                    twin=ref[:,[1,0,3,2]]
                    prev=base[fam]["panels"][panel]["probe"]
                    for arm,obs in out["panels"][panel].items():
                        tag=dict(**key,panel=panel,arm=arm)
                        row=check(obs,ref,twin)
                        repaired=spoiled=0
                        for j,(y,z)in enumerate(zip(ref.flatten(),twin.flatten(),strict=True)):
                            prior=int(prev["issued"][j]==y and not prev["tie"][j])
                            success=int(obs["issued"][j]==y and not obs["tie"][j])
                            repaired+=success>prior
                            spoiled+=prior>success
                            data["items"].append(dict(**tag,record=j,truth=int(y),partner=int(z),
                              prior=prior,hit=success,**{k:obs[k][j] for k in ("top","issued","raw","score","stop","tie")}))
                        data["summary"].append(dict(**tag,**row,repaired=int(repaired),spoiled=int(spoiled)))
                        table[fam,method,panel,arm]=row
        for k in r.PANELS:
            getone=lambda tag:table["recent","aligned",k,tag]
            prev=base["recent"]["panels"][k]["plain"]
            control=table["recent","scramble",k,"probe"]["chosen"]
            pairs=data["items"]
            ref=np.array([row["truth"]for row in pairs if row["seed"]==i and row["family"]=="recent"
                        and row["method"]=="aligned"and row["panel"]==k and row["arm"]=="probe"]).reshape(-1,4,3)
            ordinary=check(prev,ref,ref[:,[1,0,3,2]])["chosen"]
            a=getone("probe")
            d=getone("exchange")["donor"]
            n=a["n"]
            lead=a["chosen"]-max(ordinary,getone("cyclic")["chosen"])
            ok=int(a["chosen"]>=n*(.8 if k=="common"else .65)and lead>=.20*n
                   and (k!="novel"or d>=.60*n) and replay and a["chosen"]-control>=.10*n)
            row=dict(seed=i,panel=k,n=n,answers=a["chosen"],control=control,
                complete=a["whole"],ordinary=ordinary,swapped=d,lead=lead,one=getone("one")["chosen"],
                replayed=replay,qualify=ok,primary=int(k!="challenge"))
            data["controls"].append(row)
            print(*row.values())
    for name,rows in data.items():
        for j in range(0,len(rows),3300):
            fn="footlightr_%s_%02d.csv"%(name,1+j//3300)
            report.output(fn,rows[j:j+3300])
            assert (report.HERE/"metrics"/fn).stat().st_size<940000


if __name__=="__main__":emit()
