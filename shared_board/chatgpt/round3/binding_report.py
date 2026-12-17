"""R3BIND. Score both directions, including layouts whose crossed moment vanishes."""
from pathlib import Path
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gesture_world import fingerprint
from binding_exam import conditions,data,visual,store_view,ARMS,TAGS,OUT,CODE,BATCH,UPDATES,practice
from mep_exam import load
from canvas_report import write


def report():
    torch.set_num_threads(1)
    root=OUT/CODE
    stored={}
    panels=[]
    first=practice()
    pairs={}
    fields={}
    for k,s in conditions():
        x,y=data(k,s)
        pairs[k,s]=(x,y)
        for arm in ARMS:
            v=store_view(visual(x,y),arm)
            fields[k,s,arm]=(fingerprint((v,)),int(v[::2].eq(v[1::2]).all(-1).sum()))
    for tag in TAGS:
        d=load(root/(tag+"_test.json"))
        seed=int(tag[-1])
        r=torch.Generator().manual_seed(98681+seed)
        plan=torch.randint(first[1].numel(),(UPDATES,BATCH),generator=r)
        assert d["schedule"]==fingerprint((*first,plan)) and d["tag"]==tag
        assert set(d["arms"])==set(ARMS) and d["images"]==len(first[1])
        assert d["batch"]==BATCH and d["updates"]==UPDATES
        for arm in ARMS:
            doc=d["arms"][arm]
            assert doc["parameters"]==1313 and doc["channels"]==32
            cases={(v["style"],v["salt"]):v for v in doc["tests"]}
            assert len(doc["tests"])==len(cases) and set(cases)==set(pairs)
            for (k,s),row in cases.items():
                x,y=pairs[k,s]
                assert fields[k,s,arm]==(row["storage"],row["same"])
                p=torch.tensor(row["pred"])
                assert p.shape==y.shape and (p>=0).all() and (p<16).all()
                yes=p.eq(y)
                correct=100*yes.double().mean().item()
                together=yes.all(-1).view(-1,2).all(-1)
                whole=together.double().mean().item()*100
                twin=(p[::2]!=p[1::2]).double().mean().item()*100
                if arm=="marg":
                    assert row["same"]==len(together) and twin==0
                    assert correct<=50 and whole==0
                if k=="counterexample" and arm in ("joint","round"):
                    assert row["same"]==1 and whole==0
                passed=int(correct>=95 and whole>=90)
                panels.append(dict(model=tag[0]+arm,seed=seed,style=k,salt=s,
                          maps=len(p),cues=y.numel(),collisions=row["same"],individual=correct,
                          twin=twin,complete=whole,passed=passed))
        print(tag,"verified",flush=True)
    write(root/"per_panel.csv",panels)


if __name__=="__main__":
    report()
