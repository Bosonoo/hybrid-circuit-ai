"""Oppose the same command words and ask about the same place from the resulting state."""
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import coxswain_run as previous
import fairlead_run as old
import helmsman_fit as train
from helmsman_fit import torch,read,save,sha,pin,fingerprint,place,guard,ARMS,MODES,DECK,EXTRA
from helmsman_cases import SHAPE,STYLES,trials,play
from fairlead_cases import ORDERS
from loom_counts import rows


def code():
    return dict(base=pin(previous.code()),experiment=pin(train.code()),run=sha(Path(__file__)))


def prior(h,i):
    d=previous.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    r,=[r for r in rows("runs","coxswain")if r["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert z["cfg"]["code"]==previous.code()and sha(d/"repeat.json")==r["repeat"]
    return z


def conflicts(floor,nets,rev):
    def ask(state,words):return old.anticipate(floor,nets,state,words,rev)
    messages=play("direct")
    start,_,_,o=ask(floor.empty(24),[x["start"]for x in messages])
    check=fingerprint(start)
    rows=[]
    for family in STYLES:
        for earlier in (0,1):
            for halt in (0,1):
                lines=[x[STYLES.index(family)][earlier][halt]for x in trials()]
                rows.append((family,earlier,halt,lines))
    output={}
    for f,e,h,lines in old.order(rows,rev):
        mid,_,_,pick=ask(start,lines)
        end,value,_,later=ask(mid,[x["later"]for x in messages])
        assert fingerprint(start)==check
        recalled=old.old.yes(floor.surface,old.old.decode(floor.surface,value[1][0]),
                       [v["foil"]for v in messages])[:,2]
        samples={}
        for a in MODES:
            samples[a]=[dict(j=j,opening=int(o[a]["still"][j]),choice=int(pick[a]["answer"][j]),
                         wait=int(pick[a]["still"][j]),after=int(later[a]["answer"][j]),
                         gap=int(pick[a]["gap"][j]),name=int(recalled[j]))for j in range(24)]
        output[f,e,h]=dict(family=f,early=e,halt=h,original=check,inputs=pin(lines),middle=fingerprint(mid),
                           finish=fingerprint(end),choices=fingerprint((o,pick,later)),observed=samples)
    return [output[k,e,h]for k,e,h,_ in rows]


def stories_and_pairs(floor,nets,rev,ref):
    if rev:pairs=conflicts(floor,nets,rev)
    with patch.object(previous,"MODES",MODES):
        stories=previous.transfer(floor,nets,rev)
    if not rev:pairs=conflicts(floor,nets,rev)
    for x,y in zip(stories,ref["stories"],strict=True):
        assert all(x[k]==y[k]for k in ("anchor","cue","response","end","panel"))
        assert x["rows"]["direct"]==y["rows"]["direct"]
    return stories,pairs


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    ref=prior(h,i)
    floor=train.Floor(h,out,i)
    oldnet,r=train.base.load(h,i,"direct")
    assert ref["cfg"]["base"]==floor.mark==r["cfg"]["author"]
    assert fingerprint(oldnet.state_dict())==ref["cfg"]["model"]["direct"]
    nets={"direct":oldnet}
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
        if rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        for p,depth in old.order(SHAPE,rev):
            for order in old.order(ORDERS,rev):
                key=(p,depth,order)
                block=old.examine(floor,nets,*key,rev)
                baseline=original[key]
                assert all(block[k]==baseline[k]for k in ("inputs","anchor","ending"))
                assert block["data"]["direct"]==baseline["data"]["direct"]
                data[key]=block
                guard(h,t)
            print("HELMSMAN",i,phase,p,depth,round(time.monotonic()-t,2),flush=True)
        if not rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.mark["weights"]==floor.digest()
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS],stories=stories,conflict=pairs)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
