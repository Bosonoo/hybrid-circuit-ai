"""DIALECT. Replay intact tasks, then fully crossed new combinations and held vocabulary."""
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_fit as train
import prompter_run as before
import livery_counts as masks
from prompter_run import (old,prior,SHAPE,ORDERS,cue,compare,sources,BASE,stories_and_pairs)
from dialect_fit import torch,read,save,sha,pin,fingerprint,place,guard,ARMS,MODES,DECK,EXTRA,case


def code():
    return dict(previous=pin(before.code()),experiment=pin(train.code()),run=sha(Path(__file__)),
                reference=sha(Path(masks.__file__)))


def contrast(h,t,floor,nets,rev):
    starts=[x["start"]for x in case.held()]
    state,_=floor.contact(floor.empty(24),floor.surface.lines(starts))
    anchor=fingerprint(state)
    study={}
    with patch.object(cue,"MODES",MODES):
        for k in old.order(case.KEYS,rev):
            samples=case.task(*k)
            values={}
            for p in old.order(range(4),rev):
                words=[v[p]for v in samples]
                values[p]=cue.frozen(floor,state[0],words,nets,rev)
            study[k]=dict(lines=pin(samples),observed={a:[values[p][a]for p in range(4)]for a in MODES})
            if len(study)%40==0:guard(h,t)
    assert anchor==fingerprint(state)
    blocks=[study[k]for k in case.KEYS]
    assert pin([z["lines"]for z in blocks])==train.TEST
    return dict(anchor=anchor,blocks=blocks)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    ref,diagnostic=sources(h,i)
    floor=train.Floor(h,out,i)
    oldnet,r=train.previous.base.load(h,i,"direct")
    assert ref["cfg"]["base"]==floor.mark==r["cfg"]["author"]
    nets={"direct":oldnet,"original":train.previous.load(h,i,"balanced")[0]}
    for x,y in BASE:assert fingerprint(nets[x].state_dict())==ref["cfg"]["model"][y]
    nets["close"]=train.prior.load(h,i,"close")[0]
    for a in ARMS:
        net,receipt=train.load(h,i,a)
        assert receipt["cfg"]["author"]==floor.mark and receipt["cfg"]["old"]==pin(r["cfg"])
        assert sum(v.numel()for v in net.parameters())==7047
        nets[a]=net
    assert tuple(nets)==MODES
    model={a:fingerprint(net.state_dict())for a,net in nets.items()}
    cfg=dict(seed=i,code=code(),model=model,base=floor.mark,deck=DECK,extra=EXTRA,prior=pin(ref),
             contrast=pin(diagnostic),tasks=train.TEST,engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if phase=="repeat":assert x["proof"]==read(d/"exam.json")["proof"]
        return
    rev=phase=="repeat"
    original={(r["panel"],r["depth"],r["place"]):r for r in ref["blocks"]}
    data={}
    with patch.object(old,"MODES",MODES),patch.object(prior,"MODES",MODES),patch.object(before,"MODES",MODES):
        if rev:wider=contrast(h,t,floor,nets,rev)
        if rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        for p,depth in old.order(SHAPE,rev):
            for order in old.order(ORDERS,rev):
                key=(p,depth,order)
                block=old.examine(floor,nets,*key,rev)
                baseline=original[key]
                assert all(block[k]==baseline[k]for k in ("inputs","anchor","ending"))
                compare(block["data"],baseline["data"])
                data[key]=block
                guard(h,t)
            print("DIALECT",i,phase,p,depth,round(time.monotonic()-t,2),flush=True)
        if not rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        commands=before.replay(h,i,floor,nets,rev,pairs,diagnostic)
        if not rev:wider=contrast(h,t,floor,nets,rev)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.mark["weights"]==floor.digest()
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS],stories=stories,conflict=pairs,commands=commands,additional=wider)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
