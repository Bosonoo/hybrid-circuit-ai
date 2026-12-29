"""Replay the same logged questions with a shared current from this message only."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cantilever_fit as train
import cantilever_material as sensor
import prompter_run as protocol
from cantilever_fit import torch,read,save,sha,pin,place,guard,ARMS,MODES,fingerprint,DECK,EXTRA
from prompter_run import (old,prior,SHAPE,ORDERS,sources,BASE,stories_and_pairs,replay,compare)


def code():
    return dict(prior=pin(protocol.code()),fit=pin(train.code()),run=sha(Path(__file__)))


@contextmanager
def listening(h,i,floor):
    # Scope to the same surfaces and experiment process. No observer has a bank update path.
    origin=sensor.origin(h,i)
    actor,p=sensor.fixed(h,i,origin)
    make=floor.surface.lines
    earlier=old.cell.observe
    last=None
    def hear(lines):
        nonlocal last
        words=tuple(lines)
        seen=make(words)
        last=(words,seen)
        return seen
    def read_current(layer,seen,memory):
        words,prior_seen=last
        assert seen is prior_seen and layer is floor.layer
        obs=earlier(layer,seen,memory)
        incoming,_,_=sensor.extract(actor.author,p,words)
        return sensor.paired(obs,incoming)
    with patch.object(floor.surface,"lines",hear),patch.object(old.cell,"observe",read_current):
        yield
    assert sensor.identity(actor)==origin["actor"]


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
    for a in ("control",*ARMS):
        net,receipt=train.load(h,i,a)
        assert receipt["cfg"]["author"]==floor.mark and receipt["cfg"]["old"]==pin(r["cfg"])
        assert sum(v.numel()for v in net.parameters())==7047
        nets[a]=net
    assert tuple(nets)==MODES
    model={a:fingerprint(net.state_dict())for a,net in nets.items()}
    training=read(d/"material.json")
    assert training["cfg"]==sensor.origin(h,i)
    cfg=dict(origin=pin(training),seed=i,code=code(),model=model,base=floor.mark,deck=DECK,extra=EXTRA,prior=pin(ref),
             contrast=pin(diagnostic),engine=str(torch.__version__))
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if phase=="repeat":assert x["proof"]==read(d/"exam.json")["proof"]
        return
    rev=phase=="repeat"
    original={(r["panel"],r["depth"],r["place"]):r for r in ref["blocks"]}
    data={}
    with listening(h,i,floor),patch.object(old,"MODES",MODES),patch.object(prior,"MODES",MODES),patch.object(protocol,"MODES",MODES):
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
            print("CANTILEVER",i,phase,p,depth,round(time.monotonic()-t,2),flush=True)
        if not rev:stories,pairs=stories_and_pairs(floor,nets,rev,ref)
        commands=replay(h,i,floor,nets,rev,pairs,diagnostic)
    assert model=={a:fingerprint(net.state_dict())for a,net in nets.items()}
    assert floor.mark["weights"]==floor.digest()
    proof=dict(cfg=cfg,blocks=[data[p,d,k]for p,d in SHAPE for k in ORDERS],stories=stories,conflict=pairs,commands=commands)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(h,t)
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t))


if __name__=="__main__":
    train.setup()
    for v in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
