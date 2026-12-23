"""FOOTLIGHT. Read numerical results and publish codes, never text."""
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import footlight_run as r


def check(points,answer,partner):
    n=answer.shape[0]
    view=lambda k:np.array(points[k]).reshape(n,4,3)
    got=view("issued")
    tied=view("tie").astype(bool)
    single=(got==answer)&~tied
    assert len(points["raw"])==n*4*3
    count=lambda z:int(z.sum())
    return dict(n=single.size,chosen=count(single),donor=count((got==partner)&~tied),
       job=count(single[:,:,0]),tool=count(single[:,:,1]),effect=count(single[:,:,2]),
       full=count(single.all(-1)),whole=count(single.all((1,2))),
       bad=count(got<0),no_stop=count(view("stop")==0),ties=count(tied))


def emit():
    h=report.DATA.resolve()
    get=lambda p:report.read(p.relative_to(h))
    data=defaultdict(list)
    for i in (1,2,3):
        p=h/("v2footlight"+str(i))
        if not (p/"result.json").exists():continue
        earlier=h/("v2knotwork"+str(i))
        cfg=get(p/"settings.json")
        setup=r.digest(p/"settings.json")
        assert cfg["seed"]==i and cfg["files"]==r.signatures()
        assert cfg["held"]==r.signature([list(r.situations(k))for k in r.PANELS])
        assert r.digest(earlier/"restart.json")==cfg["replay"]
        record=get(p/"result.json")
        assert record["settings"]==setup
        result=r.digest(p/"result.json")
        restart=int((p/"restart.json").exists())
        if restart:assert get(p/"restart.json")==dict(result=result,settings=setup)
        course,words,pieces=r.old.contacts(h,i)
        assert r.signature(course)==get(earlier/"settings.json")["training"]
        table={}
        for a in r.ARMS:
            state=record["arms"][a]
            assert state["learned"]==get(earlier/(a+".json"))["learned"]
            source=dict(seed=i,family=a)
            data["sources"].append(dict(**source,learned=state["learned"],setup=setup,
                test=cfg["held"],result=result,replay=restart,queries=r.signature(state["query"])))
            for task,line in zip(r.TOPICS,state["query"]):
                assert len(line)==16 and min(line)>=0 and abs(sum(line)-1.)<1.e-6
                data["query"].append(dict(**source,task=task,**{"v"+str(k):v for k,v in enumerate(line)}))
            for k in r.PANELS:
                cases=list(r.situations(k))
                ref=np.array([[words.index(w)for w in gold]for x,y,gold in cases]).reshape(-1,4,3)
                twin=ref[:,[1,0,3,2]]
                assert (twin!=ref).all()
                for arm,obs in state["panels"][k].items():
                    key=dict(**source,panel=k,arm=arm)
                    row=check(obs,ref,twin)
                    data["summary"].append(dict(**key,**row))
                    table[a,k,arm]=row
                    for j,(y,z)in enumerate(zip(ref.flatten(),twin.flatten(),strict=True)):
                        data["items"].append(dict(**key,record=j,truth=int(y),partner=int(z),
                            **{name:obs[name][j]for name in ("top","issued","raw","score","stop","tie")}))
        for k in r.PANELS:
            getone=lambda tag:table["recent",k,tag]
            a=getone("probe")
            d=getone("exchange")["donor"]
            n=a["n"]
            lead=a["chosen"]-max(getone("plain")["chosen"],getone("cyclic")["chosen"])
            ok=int(a["chosen"]>=n*(.8 if k=="common"else .65)and lead>=.20*n
                   and (k!="novel"or d>=.60*n) and restart)
            data["controls"].append(dict(seed=i,panel=k,n=n,mixture=a["chosen"],
                   complete=a["whole"],ordinary=getone("plain")["chosen"],swapped=d,
                   lead=lead,all_mean=getone("all")["chosen"],one=getone("one")["chosen"],
                   replaced=getone("replace")["chosen"],appended=getone("append")["chosen"],
                   gru_replace=table["gru",k,"replace"]["chosen"],replayed=restart,qualify=ok,
                   primary=int(k!="challenge")))
            print(*data["controls"][-1].values())
    for name,rows in data.items():
        for j in range(0,len(rows),3600):
            fn="footlight_%s_%02d.csv"%(name,1+j//3600)
            report.output(fn,rows[j:j+3600])
            assert (report.HERE/"metrics"/fn).stat().st_size<940000


if __name__=="__main__":emit()
