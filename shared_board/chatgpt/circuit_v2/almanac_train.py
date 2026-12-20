"""ALMANAC. Fixed practice, no selection on held results. Run on CPU."""
from pathlib import Path
import argparse
import io
import sys
import time
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from caravan_train import (setup,prior,FAMILIES,weights,load,store,count,signature,
                           assign,raw_weights,digest)
from almanac_cases import sign,audit,course,TASKS
from almanac_cell import Timeline,output,ARMS,WIDTH,CELLS,BIAS,GAIN,electrodes
from almanac_sense import observe,labels,alphabet,array,join

LOCK="2c1dbc695da20d789a237d178a78d239937244e091c62f3a3fab4a0306a95c2b"
EPOCHS=12
N=1536
RATE=.003
BATCH=64
START=7247909
DECAY=.01
STEPS=N*len(TASKS)*EPOCHS//BATCH


def new(seed):
    torch.manual_seed(START+seed)
    return Timeline()


def order(seed):
    gen=torch.Generator().manual_seed(START+811+seed)
    return torch.cat([torch.randperm(N*len(TASKS),generator=gen) for _ in range(EPOCHS)]).view(-1,BATCH)


def config(family,i,actor,origin):
    seen={k:digest(Path(__file__).with_name(k+".py")) for k in
          ("almanac_cases","almanac_cell","almanac_world","almanac_sense","almanac_train",
           "keyway_world","keyway_cell","caravan_train","bookplate_train","bookplate_cell",
           "typecase_cell","caravan_run","porthole_cell","porthole_light")}
    return dict(family=family,seed=i,parent=origin,code=seen,lock=LOCK,width=WIDTH,cells=CELLS,
                rate=RATE,bias=BIAS,gain=GAIN,clip=1.,decay=DECAY,epochs=EPOCHS,n=N,batch=BATCH,
                updates=STEPS,alphabet=alphabet(actor),state=CELLS*WIDTH,output=4096,engine=str(torch.__version__),
                cpu=1,salt=START,weight0=raw_weights(new(i)),fit=count(new(i)),order=array(order(i)))


def opt(net):
    return torch.optim.AdamW(net.parameters(),lr=RATE,weight_decay=DECAY)


def update(net,optim,arm,rail,batch,j,ans):
    optim.zero_grad(set_to_none=True)
    y=ans[j]
    words,end,go,g=net(*join(batch,j),rail,arm)
    n=y[:,1]
    stops=torch.arange(5)[None,:]>=n[:,None]
    term=F.cross_entropy(words.reshape(-1,4096),y[:,2:].flatten(),ignore_index=-1)
    halt=F.binary_cross_entropy_with_logits(end,stops.float())
    act=F.binary_cross_entropy_with_logits(go,y[:,0].float())
    loss=term+halt+act
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    pred=output((words,end,go,g))
    info=dict(loss=float(loss.detach()),word=float(term.detach()),stop=float(halt.detach()),
              key=float(act.detach()),norm=float(grad),route=float(net.address.weight.grad.norm()),
              rates=float(net.rate.weight.grad.norm()),right=int((pred==y).all(1).sum()))
    optim.step()
    return info


@torch.no_grad()
def practice(net,arm,rail,batch,ans):
    ys=[output(net(*join(batch,j),rail,arm)) for j in torch.arange(len(ans)).split(BATCH)]
    success=(torch.cat(ys)==ans).all(1)
    return dict(answers=int(success.sum()),all_six=int(success.view(N,-1).all(1).sum()))


def train(path,seed,arm,meta,cfg,data,rail,y):
    net=new(seed)
    adam=opt(net)
    assert raw_weights(net)==cfg["weight0"]
    log=[]
    checked=[]
    time0=time.monotonic()
    init=practice(net,arm,rail,data,y)
    for i,j in enumerate(order(seed),1):
        r=update(net,adam,arm,rail,data,j,y)
        log.append(dict(step=i,**r))
        if i==100:
            f=io.BytesIO()
            torch.save(dict(model=net.state_dict(),optimizer=adam.state_dict(),rng=torch.get_rng_state()),f)
            f.seek(0)
            state=torch.load(f,map_location="cpu",weights_only=True)
            twin=new(seed)
            twin.load_state_dict(state["model"])
            shadow=opt(twin)
            shadow.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
        if 100<i<=110:
            assert r==update(twin,shadow,arm,rail,data,j,y)
            for p,q in zip(net.parameters(),twin.parameters(),strict=True):
                assert torch.equal(p,q)
                a,b=adam.state[p],shadow.state[q]
                assert set(a)==set(b) and all(torch.equal(a[k],b[k]) for k in a)
            checked.append(i)
        if i in (1,110,576,1152,1728):
            print(arm,i,round(r["loss"],4),r["right"],round(time.monotonic()-time0,2),flush=True)
    assert i==STEPS and checked==list(range(101,111)) and log[0]["route"]>0 and log[0]["rates"]>0
    final=practice(net,arm,rail,data,y)
    out=path/(arm+".f32")
    if not out.exists():
        weights(out,net)
    assert raw_weights(net)==digest(out)
    return dict(settings=signature(cfg),arm=arm,sha=raw_weights(net),seconds=time.monotonic()-time0,
                train=meta,initial=init,final=final,restart=checked,updates=log)


def verified(root,family,seed):
    setup("cpu",START+seed)
    assert sign(audit())==LOCK
    actor,atlas,origin=prior(root,family,seed,"live")
    cfg=config(family,seed,actor,origin)
    return actor,atlas,cfg,root/("v2almanacfit"+family+str(seed))


def verify_parent(actor,cfg):
    assert raw_weights(actor.net.net)==cfg["parent"]["language"]["language"]["sha256"]
    assert raw_weights(actor.net.reader)==cfg["parent"]["hash"]


def fit(root,family,seed):
    actor,atlas,cfg,path=verified(root,family,seed)
    path.mkdir(exist_ok=True)
    if not (path/"settings.json").exists():
        store(path/"settings.json",cfg)
    assert load(path/"settings.json")==cfg
    batch=None
    for arm in ARMS:
        saved=path/(arm+".json")
        if saved.exists():
            doc=load(saved)
            assert doc["settings"]==signature(cfg) and doc["sha"]==digest(path/(arm+".f32"))
            continue
        if batch is None:
            start=time.monotonic()
            rows=list(course(seed))
            batch,meta=observe(actor,atlas,rows)
            assert meta.pop("optical")==N*(1+len(TASKS))
            del meta["reads"]
            meta.update(seconds=time.monotonic()-start)
            y=labels(alphabet(actor),rows)
            print(family,seed,round(meta["seconds"],1),meta["tokens"],flush=True)
        doc=train(path,seed,arm,meta,cfg,batch,electrodes(actor),y)
        verify_parent(actor,cfg)
        store(saved,doc)
        print(arm,doc["initial"],doc["final"],round(doc["seconds"],2),flush=True)


def restore(root,family,seed):
    actor,atlas,cfg,path=verified(root,family,seed)
    assert load(path/"settings.json")==cfg
    nets={}
    for arm in ARMS:
        history=load(path/(arm+".json"))
        assert history["settings"]==signature(cfg) and history["arm"]==arm
        assert history["restart"]==list(range(101,111))
        net=new(seed)
        assign(path/(arm+".f32"),net)
        assert raw_weights(net)==history["sha"]==digest(path/(arm+".f32"))
        nets[arm]=net.eval().requires_grad_(False)
    return actor,atlas,nets,cfg


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    fit(**vars(cli.parse_args()))
