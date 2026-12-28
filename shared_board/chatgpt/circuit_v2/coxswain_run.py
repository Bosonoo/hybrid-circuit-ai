"""COXSWAIN. Run independent internal author and route branches with the teaching observer removed."""
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_run as old
import coxswain_fit as train
from coxswain_fit import torch,read,save,sha,pin,fingerprint,place,guard,ARMS,MODES,DECK,EXTRA
from coxswain_cases import SHAPE,ORDERS,PANELS,play
from tacet_cases import QUIET
from loom_counts import rows

def code():
    return dict(base=pin(old.code()),experiment=pin(train.code()),run=sha(Path(__file__)))


def prior(h,i):
    d=old.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    r,=[r for r in rows("runs","fairlead")if r["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert z["cfg"]["code"]==old.code()and sha(d/"repeat.json")==r["repeat"]
    return z


def transfer(floor,nets,reverse):
    def messages(state,lines):return old.anticipate(floor,nets,state,lines,reverse)
    intro=[r["start"]for r in play("direct")]
    state,_,choice,first=messages(floor.empty(24),intro)
    start=fingerprint(state)
    out={}
    for p in old.order(PANELS,reverse):
        group=play(p)
        assert [r["start"]for r in group]==intro
        next_state,r,order,pick=messages(state,[v["ask"]for v in group])
        finish,q,last,follow=messages(next_state,[v["later"]for v in group])
        assert start==fingerprint(state)
        # Unprivileged decisions above. All references below remain with the examiner.
        s=floor.surface
        cast=old.old.yes(s,old.old.decode(s,r[1][0]),[v["role"]for v in group])
        retell=old.old.yes(s,old.old.decode(s,q[1][0]),[v["foil"]for v in group])[:,2]
        trials={}
        for m in MODES:
            wait=pick[m]["still"]
            chosen=pick[m]["answer"]
            command=chosen.eq(0)
            opening=first[m]["still"]
            later=follow[m]["answer"].eq(0)
            accepted=wait if p in QUIET else command
            controls=cast.all(1)if p not in QUIET else torch.ones_like(wait)
            values=dict(initial=choice,default=order,end=last,signal=chosen,opening=opening,wait=wait,
                      explicit=chosen.eq(1),delegate=command,permitted=accepted,next=later,cast=cast.all(1),
                      retell=retell,complete=opening&later&accepted,strict=opening&later&accepted&controls&retell)
            trials[m]=[{k:int(u[j])for k,u in values.items()}for j in range(24)]
        out[p]=dict(anchor=start,cue=pin(group),response=fingerprint(next_state),end=fingerprint(finish),
                    activity=fingerprint((first,pick,follow)),rows=trials)
    return [dict(panel=p,**out[p])for p in PANELS]


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    ref=prior(h,i)
    floor=train.Floor(h,out,i)
    oldnet,r=train.old.load(h,i,"across")
    assert ref["cfg"]["base"]==floor.mark==r["cfg"]["source"]
    assert fingerprint(oldnet.state_dict())==ref["cfg"]["model"]["across"]
    nets={"across":oldnet}
    for a in ARMS:
        net,receipt=train.load(h,i,a)
        assert receipt["cfg"]["author"]==floor.mark and receipt["cfg"]["old"]==pin(r["cfg"])
        assert sum(v.numel()for v in net.parameters())==7047
        nets[a]=net
    model={a:fingerprint(net.state_dict())for a,net in nets.items()}
    cfg=dict(seed=i,code=code(),model=model,base=floor.mark,deck=DECK,extra=EXTRA,prior=pin(ref),
             engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if phase=="repeat":assert x["proof"]==read(d/"exam.json")["proof"]
        return
    rev=phase=="repeat"
    original={(r["panel"],r["depth"],r["place"]):r for r in ref["blocks"]}
    data={}
    with patch.object(old,"MODES",MODES):
        if rev:stories=transfer(floor,nets,rev)
        for p,depth in old.order(SHAPE,rev):
            for order in old.order(ORDERS,rev):
                key=(p,depth,order)
                block=old.examine(floor,nets,*key,rev)
                baseline=original[key]
                assert all(block[k]==baseline[k]for k in ("inputs","anchor","ending"))
                assert block["data"]["across"]==baseline["data"]["across"]
                data[key]=block
                guard(h,t)
            print("COXSWAIN",i,phase,p,depth,round(time.monotonic()-t,2),flush=True)
        if not rev:stories=transfer(floor,nets,rev)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.mark["weights"]==floor.digest()
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS],stories=stories)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
