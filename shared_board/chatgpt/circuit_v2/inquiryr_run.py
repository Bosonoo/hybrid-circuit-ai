"""INQUIRYR. Change key and query together under the same spelling course."""
from pathlib import Path
import copy
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_run as old
import inquiryr_cases as cases
from inquiry_run import probe,task,r,cell,read,put,signature,digest,order,FITS

LOCK="b9986c530c92f3dfd98ae02945e605feab59e050119b50699a8a073584ce2557"
CODE=("inquiryr_run","inquiryr_cases",*old.CODE)
PANELS=(*task.PANELS,"further")
MODES=(*task.MODES,*("query_"+s for s in FITS))


def folder(h,a,i,k):
    return h/("v2inquiryr"+k+a+str(i))


def config(h,a,i,k):
    root=old.folder(h,a,i,k)
    assert cases.lock()==LOCK
    original=old.config(h,a,i,k)
    assert read(root/"settings.json")==original
    assert read(root/"restart.json")==dict(result=digest(root/"result.json"),matched=1)
    cfg=dict(original)
    cfg.update(study=LOCK,base=digest(root/"restart.json"),code=probe.desk.files(CODE),
               changed=4640+(7712 if k=="local" else 7872))
    return cfg


def thaw(net):
    # No changes to the shared word transformation, alphabet, enable or release.
    net.requires_grad_(False)
    module=net.local if net.kind=="local" else net.near
    return list(net.topic.requires_grad_(True).parameters())+list(module.requires_grad_(True).parameters())


def deposit(net,bundle,rows):
    pair,_,_,sham=r.take(bundle,rows)
    return net.load_pair(pair,cell.phase("signed",sham))


def reference(root,net,arm):
    previous=read(root/(arm+".json"))
    before=copy.deepcopy(net)
    path=root/(arm+".pt")
    assert previous["parameters"]==digest(path)
    before.topic.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    assert r.checksum(before)==previous["weights"]
    return before


def train(p,cfg,fixed,plan,arm,again,bundle,previous):
    assert arm in FITS
    net=copy.deepcopy(fixed)
    params=thaw(net)
    assert sum(z.numel() for z in params)==cfg["changed"]
    adam=torch.optim.Adam(params,lr=cfg["rate"])
    idx,forms=order(cfg["seed"])
    bank,target,prompts,use,true,wrong=plan
    guide=wrong if arm=="shuffle" else true
    weight=cfg["weight"] if arm!="answer" else 0.
    samples=[]
    assert len(idx)==cfg["steps"] and idx.shape[1]==cfg["batch"]
    for step,(rows,asks) in enumerate(zip(idx,forms),1):
        adam.zero_grad(set_to_none=True)
        now=deposit(net,bundle,rows)
        if step==1:
            assert torch.equal(now,deposit(fixed,bundle,rows))
            assert torch.allclose(now,bank[rows],atol=1.e-5,rtol=1.e-5)
        field=net.hear(now,prompts[asks])
        spell=cell.cost(net,field,target[rows])
        loss=((field.evidence.view(-1,6,32)-guide[rows]).square().sum(-1)*use[rows]).mean()
        total=spell+weight*loss
        total.backward()
        kgrad=torch.linalg.vector_norm(torch.cat([z.grad.view(-1) for z in params[2:]]))
        if step==1:
            assert kgrad.item()>0
        scale=torch.nn.utils.clip_grad_norm_(params,cfg["clip"],error_if_nonfinite=True)
        adam.step()
        if step in (1,2,4,8) or step%16==0:
            samples.append(dict(step=step,spell=spell.item(),loss=loss.item(),norm=scale.item(),keys=kgrad.item()))
    post=r.checksum(net)
    assert r.checksum(fixed)==cfg["original"]!=post
    assert all(torch.equal(t,fixed.state_dict()[n]) for n,t in net.state_dict().items() if not n.startswith(("topic.","near.","local.")))
    out=p/(arm+".pt")
    if not again and not out.is_file():
        r.atomic(out,lambda f:torch.save(net.state_dict(),f))
    trial=copy.deepcopy(fixed)
    trial.load_state_dict(torch.load(out,weights_only=True,map_location="cpu"))
    assert r.checksum(trial)==post
    log=dict(arm=arm,setup=signature(cfg),weights=post,parameters=digest(out),accepted=int(use.sum()),
         altered=int(((true!=wrong).any(-1)&use).sum()),samples=samples,
         order=signature([idx.tolist(),forms.tolist()]))
    assert all(log[k]==previous[k] for k in ("accepted","altered","order"))
    put(p/(arm+".json"),log,again)
    return trial



def verify(values):
    assert set(values)==set(PANELS)
    totals={}
    for panel,per in values.items():
        assert set(per)==set(MODES)
        totals[panel]={name:old.count(tab,per["fixed"]) for name,tab in per.items()}
        for name in FITS:
            compare=old.count(per[name],per["query_"+name])
            totals[panel][name].update(query_repairs=compare["fixed"],query_losses=compare["spoiled"])
        for name in MODES:
            totals[panel][name].setdefault("query_repairs",0)
            totals[panel][name].setdefault("query_losses",0)
    g=task.gate(totals)
    further=totals["further"]
    g*=task.gate(dict(totals,new=further))
    return totals,int(g and further["paired"]["complete"]>=further["query_paired"]["complete"]+4)


def score(h,a,i,k,again):
    p=folder(h,a,i,k)
    p.mkdir(exist_ok=True)
    cfg=config(h,a,i,k)
    setup=put(p/"settings.json",cfg,again)
    root=old.folder(h,a,i,k)
    base,pins=old.models(h,read(root/"settings.json"))
    data=old.lessons(base,pins)
    course=r.prepare(pins,task.deck("lesson"))
    prior=read(root/"result.json")
    nets={"fixed":base}
    for arm in (FITS[::-1] if again else FITS):
        nets["query_"+arm]=reference(root,base,arm)
        nets[arm]=train(p,cfg,base,data,arm,again,course,read(root/(arm+".json")))
    results={}
    for panel in PANELS:
        rows=cases.panel() if panel=="further" else task.deck(panel)
        bundle=r.prepare(pins,rows)
        results[panel]={key:r.results(nets[key],bundle,"signed") for key in MODES}
        if panel!="further":
            for key in task.MODES:
                assert results[panel][key if key=="fixed" else "query_"+key]==prior["tables"][panel][key]
    totals,passed=verify(results)
    receipt={m:digest(p/(m+".json")) for m in FITS}
    obj=dict(setup=setup,arms=receipt,tables=results,totals=totals,passed=passed)
    sha=put(p/"result.json",obj,again)
    if again:
        put(p/"restart.json",dict(result=sha,matched=1))
    print(a,i,k,again,[(totals["further"][m]["answers"],totals["further"][m]["complete"]) for m in MODES],
          totals["retention"]["paired"]["spoiled"],passed,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.monotonic()
    score(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],"--restart" in sys.argv)
    print(round(time.monotonic()-t,1))
