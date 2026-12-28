"""HEADLAND. Deposit, command, speaker contacts and abstention as in SWITCHMAN."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from headland_fit import (torch,base,read,save,fingerprint,sha,pin,setup,load,place,limit,DECK,w,task,code,ARMS,ALL)
import switchman_run as original
from switchman_run import panel,instruments


def version():return dict(inputs=pin(code()),run=sha(Path(__file__)),reference=pin(original.version()))


@torch.no_grad()
def run(home,i,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    folder=place(home,i)
    limit(home,t)
    old,s=base.load_base(home,i)
    floor,encoder,head,meta=instruments(home,i,"rc",old,s)
    layers={}
    for a in ARMS:
        layers[a],end=load(home,i,a)
        assert end["cfg"]["parent"]==fingerprint(head.state_dict())
    ids={a:fingerprint(x.state_dict())for a,x in layers.items()}
    model=fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
    cfg=dict(deck=DECK,code=version(),parent=model,reader=fingerprint(head.state_dict()),models=ids,seed=i)
    dst=folder/(phase+".json")
    if dst.exists():
        doc=read(dst)
        assert doc["proof"]["cfg"]==cfg and doc["stamp"]==pin(doc["proof"])
        return
    cases=[]
    for section,depths in task.DEPTHS.items():
        for d in depths:cases.append((section,d))
    blocks={}
    for k in sorted(range(len(cases)),reverse=rev):
        name,d=cases[k]
        part=panel(s,task.block(name,d),floor,old,encoder,head,layers,rev)
        blocks[k]=dict(deck=name,depth=d,**part)
        limit(home,t)
    proof=dict(cfg=cfg,blocks=[blocks[k]for k in range(len(cases))])
    assert model==fingerprint((head.state_dict(),floor.state_dict(),encoder.state_dict()))
    assert all(ids[a]==fingerprint(layers[a].state_dict())for a in ARMS)
    if rev:assert proof==read(folder/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))
    print("HEADLAND",phase,i,pin(proof)[:14],round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":
    setup()
    for v in sys.argv[3:]:run(Path(sys.argv[1]),int(v),sys.argv[2])
