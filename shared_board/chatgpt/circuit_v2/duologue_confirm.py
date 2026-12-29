"""DUOLOGUE. Frozen pass over verified observational records, never opened by training."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chorus_run as source
import duologue_fit as train
from duologue_fit import (sha,torch,read,save,setup,pin,ARMS,guard,place,load,fingerprint)
from chorus_run import PANELS,KEYS,choice,v

TEST=("control",*ARMS)


def reference(h,i):
    root=source.folder(h,i)
    a,b=[read(root/(k+".json"))for k in ("exam","repeat")]
    assert a==b and a["hash"]==pin(a["proof"])
    q=a["proof"]["cfg"]
    assert q["seed"]==i and q["script"]==sha(Path(source.__file__))and q["fit"]==pin(source.train.code())
    assert q["source"]==source.origin(h,i) and q["engine"]==str(torch.__version__)
    proof=read(place(h,i)/"material.json")["cfg"]
    assert q["source"]["actor"]==proof["actor"]and q["source"]["basis"]==proof["basis"]
    return root,a


def observe(root,parent,p,j):
    cfg=parent["proof"]["cfg"]
    a,b=[source.readone(root,p,j,cfg,k)for k in ("exam","repeat")]
    assert a["data"]==b["data"]and a["mark"]==parent["proof"]["parts"][p][j]
    trial=a["data"]
    loc=root/f"testonly_{p}_{j}.pt"
    assert loc==loc.resolve()and 0<loc.stat().st_size<5*2**20 and sha(loc)==trial["archive"]
    y=torch.load(loc,map_location="cpu",weights_only=True)
    assert [fingerprint(t)for t in y]==trial["signals"]and len(y)==4
    assert all(a.shape[:2]==u.shape and a.size(2)==136 for a,u in y)
    return y,trial


def readers(h,i):
    nets={};marks={}
    for a in TEST:
        m,doc=load(h,i,a)
        # The stored views already contain only the 136 intended inputs.
        n=train.cell.create(i,"middlecov").eval().requires_grad_(False)
        n.load_state_dict(m.state_dict(),strict=True)
        marks[a]=fingerprint(n.state_dict())
        assert marks[a]==doc["rows"][-1]["model"]
        nets[a]=n
    return nets,marks


def cfg(i,parent,marks):
    return dict(source=parent["hash"],seed=i,data=sha(Path(__file__)),train=pin(train.code()),
                engine=str(torch.__version__),models=marks)


@torch.no_grad()
def run(h,i,phase):
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    rev=phase=="reverse"
    root,parent=reference(h,i)
    nets,marks=readers(h,i)
    info=cfg(i,parent,marks)
    values={}
    for p in v.order(PANELS,rev):
        for j in v.order(range(len(KEYS[p])),rev):
            features,record=observe(root,parent,p,j)
            y={}
            for a in v.order(TEST,rev):
                rows={}
                for n in v.order(range(4),rev):
                    u,active=features[n]
                    rows[n]=choice(nets[a],(u,None,active))
                y[a]=[rows[n]for n in range(4)]
            values[p,j]=dict(panel=p,index=j,text=record["text"],signals=record["signals"],
                    y=y,features=record["archive"])
        guard(h,t)
    assert all(fingerprint(nets[a].state_dict())==marks[a]for a in TEST)
    proof=dict(cfg=info,tests=[values[p,j]for p in PANELS for j in range(len(KEYS[p]))])
    if rev:assert read(d/"confirm.json")["proof"]==proof
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=proof,digest=pin(proof),ms=round(1000*(time.monotonic()-t))))
    r=read(dest)
    assert r["proof"]==proof and r["digest"]==pin(proof)
    print("DUOLOGUE voices",i,phase,r["digest"],r["ms"],flush=True)


if __name__=="__main__":
    setup()
    assert sys.argv[3]in ("confirm","reverse")
    for a in sys.argv[4:]:run(Path(sys.argv[1]),int(a),sys.argv[3])
