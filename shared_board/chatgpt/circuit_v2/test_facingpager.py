"""FACINGPAGER. Fixtures, literal question check and no change to prior gate inputs."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingpager_run as r
from facingpager_run import task as t


def fixture():
    assert t.lock()==r.LOCK
    deck={k:[(t.old.FRAMES[0].format("around it"),("wings","lantern"),(35,38),1,0)]*12 for k in t.ASK}
    assert len(t.vary(t.DEV[0],deck))==8
    assert len(t.vary(t.HELD[0],deck))==9
    assert t.bag(t.HELDOUT[2])==t.bag(t.HELDOUT[3]) and t.HELDOUT[2]!=t.HELDOUT[3]
    training={}
    first=[]
    rng=np.random.default_rng(2466)
    for panel in t.DEV:
        for d in (0,1):
            for name in t.EXTEND:
                x=dict(j=0,pre=rng.normal(size=79).tolist(),gain=int(rng.integers(-1,2)))
                if name in t.ASK:
                    first.append(x)
                training[panel,d,name]=dict(samples=[dict(x,length=7)],old_pieces=4 if name in t.ASK else 0)
    model=r.fit_gate(first,r.cell.learn_gate(first,3),training,1)
    assert model["exposure"]["repeat"]["pieces"]==80 and model["exposure"]["purpose"]["pieces"]==140
    x=rng.normal(size=(12,79))
    assert np.array_equal(r.voltage(x,model)["purpose"],r.cell.select(x,model["active"])["choice"])
    rows=[]
    for panel in t.HELD:
        for d in (0,1):
            for k in t.ALL:
                ask=int(t.goal(k) in t.QUOTE)
                for j in range(12):
                    b=dict(kind=k,panel=panel,j=j,draw=d,eligible=1,ask=k,late=0,views_self=1,views_peer=1,
                           target_length=4,bag="a",pieces="p")
                    b.update({name:ask for name in t.old.GATE})
                    b.update({"choose_"+name:ask for name in t.LESSONS})
                    a={name:dict(hit=int(bool(ask)==(name in ("choice","sweep","redirect"))),peer=ask,
                        end=1,blocked=0,equal=0,empty=0,starts=0) for name in t.old.ALL}
                    rows.append(dict(row=b,scores=a))
    out=t.assess(rows)
    assert out["passed"]==1 and out["advantage"]==0
    import facingpager_final as patch
    partial=[dict(z,row={k:v for k,v in z["row"].items() if k not in t.old.GATE}) for z in rows]
    modes=t.old.ALL
    with patch.selected():
        scored=t.assess(partial)
    assert t.old.ALL==modes
    assert {k:v for k,v in out.items() if k!="proof"}=={k:v for k,v in scored.items() if k!="proof"}
    for row in rows:
        row["row"]["choose_purpose"]=0
    assert not t.assess(rows)["passed"]
    print("FACINGPAGER fixtures",r.LOCK)


def check(h,a,i):
    torch.set_num_threads(1)
    cfg=r.config(h,a,i)
    former=r.run.folder(h,a,i)
    r.previous(former,cfg)
    for panel in t.old.PANEL:
        docs=r.read(r.run.inventory.source(h,a,i,"open")/(panel+".private"))
        base=r.run.records(h,a,i,panel,docs)
        menu=t.vary(panel,base)
        if panel in t.HELD:
            for k in t.ASK:
                assert menu[k]==base[k]
            for k in t.EXTRA:
                for j,z in enumerate(menu[k]):
                    assert z[1:]==base[t.goal(k)][j][1:]
    print("FACINGPAGER prior and cases",a,i,cfg["original_count"])


if __name__=="__main__":
    fixture()
    if len(sys.argv)>1:
        check(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
