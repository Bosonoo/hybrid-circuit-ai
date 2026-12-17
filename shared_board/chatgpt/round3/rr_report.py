"""R3RETEACHR. Apply the original grading rule to fresh observations."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rt_world import scene,N,STYLES
from rr_cell import CODE,SALTS,ARMS
from lex_cell import OUT,TAGS,load
from canvas_report import write
from rt_report import mark,bootstrap,misses

def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    panels=[]
    bounds=[]
    changes=[]
    expectations={(s,k):scene(s,k) for s in SALTS for k in STYLES}
    for tag in TAGS:
        m=load(root/(tag+"_test.json"))
        assert m["tag"]==tag
        orig=load(OUT/"R3LEXR"/(tag+"_fit.json"))["models"]["all"]
        assert m["models"]=={arm:orig for arm in ARMS}
        seen={(x["salt"],x["style"]):x for x in m["panels"]}
        assert len(seen)==len(m["panels"]) and set(seen)==set(expectations)
        for (s,k),d in expectations.items():
            doc=seen[s,k]
            assert doc["proof"]==d.proof() and set(doc["arms"])==set(ARMS)
            draw=np.random.default_rng(7129+s)
            boot=draw.multinomial(N//4,np.full(N//4,4./N),size=2000)/(N//4)
            outcome={}
            for arm,rec in doc["arms"].items():
                meta=dict(model=tag[0]+arm,seed=int(tag[-1]),style=k,salt=s)
                assert rec["bytes"]==102100
                outcome[arm]=mark(d.w,rec,arm)
                score=bootstrap(meta,outcome[arm],boot,bounds)
                bad=misses(score)
                panels.append(dict(**meta,**{key:score[key] for key in outcome["prior"]},
                     exchange=score.get("exchange",""),active=np.mean(rec["active"]),
                     bytes=rec["bytes"],passed=int(not bad),failed="|".join(bad)))
            for arm in ARMS[:-1]:
                diff={k:outcome["both"][k].double()-v.double() for k,v in outcome[arm].items()}
                meta=dict(model=tag[0],seed=int(tag[-1]),style=k,salt=s,other=arm)
                bootstrap(meta,diff,boot,changes)
        print(tag,"checked",flush=True)
    for file,items in (("per_panel",panels),("intervals",bounds),("differences",changes)):
        write(root/(file+".csv"),items)


if __name__=="__main__":
    report()
