"""INQUIRY. Training-only paraphrase pairs. Unaltered reader interface at test."""
from pathlib import Path
import copy
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_cases as task
from inquiry_cases import FITS,PANELS,MODES
import underline_run as u
from underline_run import r,cell,read,put,signature,digest
import spotread_run as probe

LOCK="d0450d9b1af245a8dee1b06e6203b13329907e10b6960c862e533c5961cc05c4"
CODE=("inquiry_cases","inquiry_run","underline_run","underline_cases","duplex_run",
      "duplex_cases","duplex_cell","inset_cell","spotread_run","spotread_cases")


def folder(h,a,i,k):
    return h/("v2inquiry"+k+a+str(i))


def config(h,a,i,k):
    path=u.folder(h,a,i,k)
    assert a in probe.c.ACTORS and i in (1,2,3)
    assert k=="local" or (a=="barebriefbase" and k=="gru")
    assert task.lock()==LOCK
    assert read(path/"restart.json")==dict(verified=1,result=digest(path/"study.json"))
    old=read(path/"settings.json")
    assert old==u.config(read(r.folder(h,a,i,k)/"settings.json"),u.db.restart(u.revised.folder(h,a,i,k)))
    return dict(actor=a,seed=i,kind=k,study=LOCK,code=probe.desk.files(CODE),
       parent=digest(path/"restart.json"),setup=digest(path/"settings.json"),
       original=read(path/"spell.json")["flat"],steps=256,batch=16,rate=.001,weight=2.,clip=1.,
       initial=old["weights"],changed=4640,torch=str(torch.__version__))


def models(h,cfg):
    a,i,k=(cfg[x] for x in ("actor","seed","kind"))
    prior=u.folder(h,a,i,k)
    net=r.restored(prior,read(prior/"settings.json"),"spell")
    assert r.checksum(net)==cfg["original"]
    assert sum(x.numel() for x in net.topic.parameters())==cfg["changed"]
    assert sum(x.numel() for x in net.parameters())==cfg["initial"]
    reader,port,stamp=r.book.inherited(h,a,i,"open")
    assert stamp==read(prior/"settings.json")["inputs"]
    pins=cell.Pins(reader.net.embedding.weight,port)
    return net,pins


def order(seed):
    gen=torch.Generator().manual_seed(task.SALT+seed*101)
    idx=torch.cat([torch.randperm(256,generator=gen) for _ in range(16)]).view(256,16)
    forms=torch.randint(len(list(task.practice())),idx.shape,generator=gen)
    return idx,forms


def rotate(y,mask):
    # Preserve exactly the number and values of admitted practice readings in each lesson.
    out=y.clone()
    for j,valid in enumerate(mask):
        loc=torch.where(valid)[0]
        out[j,loc]=y[j,loc.roll(1)]
    return out


@torch.no_grad()
def lessons(net,pins):
    # Generate reference answers without seeing targets. Use targets to accept exact matches.
    pages,q,labels,sham=r.prepare(pins,task.deck("lesson"))
    b=net.load_pair(pages,cell.phase("signed",sham))
    got=[]
    signals=[]
    for loc in torch.arange(len(b)).split(8):
        out=net.hear(b[loc],q[loc])
        ok=cell.outcome(net,out,labels[loc])[0]
        got.append(ok)
        signals.append(out.evidence.view(-1,6,32))
    use=torch.cat(got)
    teacher=torch.cat(signals)
    alternate=rotate(teacher,use)
    prompts=torch.stack([pins.encode(cell.ascii_light(s)).x for row in task.practice() for s in row])
    prompts=prompts.view(-1,6,32,72)
    return b,labels,prompts,use,teacher,alternate


def train(p,cfg,fixed,plan,arm,again):
    assert arm in FITS
    net=copy.deepcopy(fixed)
    params=list(net.topic.requires_grad_(True).parameters())
    adam=torch.optim.Adam(params,lr=cfg["rate"])
    idx,forms=order(cfg["seed"])
    bank,target,prompts,use,true,wrong=plan
    guide=wrong if arm=="shuffle" else true
    weight=cfg["weight"] if arm!="answer" else 0.
    samples=[]
    assert len(idx)==cfg["steps"] and idx.shape[1]==cfg["batch"]
    for step,(rows,asks) in enumerate(zip(idx,forms),1):
        adam.zero_grad(set_to_none=True)
        field=net.hear(bank[rows],prompts[asks])
        spell=cell.cost(net,field,target[rows])
        loss=((field.evidence.view(-1,6,32)-guide[rows]).square().sum(-1)*use[rows]).mean()
        total=spell+weight*loss
        total.backward()
        scale=torch.nn.utils.clip_grad_norm_(params,cfg["clip"],error_if_nonfinite=True)
        adam.step()
        if step in (1,2,4,8) or step%16==0:
            samples.append(dict(step=step,spell=spell.item(),loss=loss.item(),norm=scale.item()))
    post=r.checksum(net)
    assert r.checksum(fixed)==cfg["original"]!=post
    assert all(torch.equal(t,fixed.state_dict()[n]) for n,t in net.state_dict().items() if not n.startswith("topic."))
    out=p/(arm+".pt")
    if not again and not out.is_file():
        r.atomic(out,lambda f:torch.save(net.topic.state_dict(),f))
    trial=copy.deepcopy(fixed)
    trial.topic.load_state_dict(torch.load(out,weights_only=True,map_location="cpu"))
    assert r.checksum(trial)==post
    log=dict(arm=arm,setup=signature(cfg),weights=post,parameters=digest(out),accepted=int(use.sum()),
         altered=int(((true!=wrong).any(-1)&use).sum()),samples=samples,
         order=signature([idx.tolist(),forms.tolist()]))
    put(p/(arm+".json"),log,again)
    return trial


def count(v,base):
    x=torch.tensor(v["exact"]).bool()
    y=torch.tensor(base["exact"]).bool()
    assert tuple(x.shape)==(128,6)
    valid=x.view(64,12).all(-1)
    paired=x.reshape(64,2,2,3).all(2).all(1)
    t=dict(answers=int(x.sum()),both=int(x.all(1).sum()),complete=int(valid.sum()),
           swaps=int(torch.tensor(v["opposite"]).sum()),source=int(torch.tensor(v["side"]).sum()),
           fixed=int((x&~y).sum()),spoiled=int((y&~x).sum()),ties=int(torch.tensor(v["tie"]).sum()))
    t.update({"set%d"%j:int(x.view(16,4,12)[:,j].sum()) for j in range(4)})
    t.update({k:int(paired[:,j].sum()) for j,k in enumerate(("name","job","item"))})
    return t


def verify(values):
    assert set(values)==set(PANELS)
    totals={}
    for panel,per in values.items():
        assert set(per)==set(MODES)
        totals[panel]={name:count(table,per["fixed"]) for name,table in per.items()}
    return totals,task.gate(totals)


def score(h,a,i,k,again):
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    cfg=config(h,a,i,k)
    setup=put(p/"settings.json",cfg,again)
    base,pins=models(h,cfg)
    data=lessons(base,pins)
    nets={"fixed":base}
    for arm in (FITS[::-1] if again else FITS):
        nets[arm]=train(p,cfg,base,data,arm,again)
    results={}
    for panel in PANELS:
        bundle=r.prepare(pins,task.deck(panel))
        results[panel]={key:r.results(nets[key],bundle,"signed") for key in MODES}
    totals,passed=verify(results)
    receipt={m:digest(p/(m+".json")) for m in FITS}
    obj=dict(setup=setup,arms=receipt,tables=results,totals=totals,passed=passed)
    sha=put(p/"result.json",obj,again)
    if again:
        put(p/"restart.json",dict(result=sha,matched=1))
    print(a,i,k,again,[(totals["new"][m]["answers"],totals["new"][m]["complete"]) for m in MODES],
          totals["retention"]["paired"]["spoiled"],passed,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    score(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
    print(round(time.monotonic()-t,1))
