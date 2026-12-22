"""ROWBIND. Train only page connections. Reuse exact exposures and baselines from VERSOR."""
from pathlib import Path
import time
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbind_cases as t
import rowbind_cell as cell
import versor_fit as former
from versor_fit import read,store,digest,signature,orig,prepare_rows,args
from inset_fit import (start,resume,checksum,proof,schedule,STEPS,BATCH,
             check_load,atomic,practice_loss,restore)
from verso_run import PARENTS

FILES=("rowbind_cell","rowbind_fit","rowbind_cases","versor_fit","versor_cases","inset_fit",
       "insetr_fit","inset_cell","inset_cases","verso_cases","book_train","bookrack_cases",
       "bookrackr_cases","wholeword_cell","recto_cases")


def folder(h,a,i):
    return h/("v2rowbind"+a+str(i))


def config(h,a,i,get=read):
    p=former.folder(h,a,i,"open")
    prior=get(p/"settings.json")
    assert prior==former.config(h,a,i,"open",get)
    rec=get(p/"result.json")
    assert get(p/"restart.json")==dict(source=digest(p/"result.json"),checked=rec["samples"],count=1152)
    assert rec["setup"]==signature(prior)
    for name in ("real","swapped"):
        assert get(p/(name+".json"))["settings"]==signature(prior)
    return dict(prior,role_deck=t.lock(),control=digest(p/"restart.json"),
        loss_scale=t.SCALE,floor=t.FLOOR,offset_seed=t.REVERSAL+i,
        files={k:digest(Path(__file__).with_name(k+".py")) for k in FILES})


def fit(p,cfg,values,version):
    net,opt=start(cfg)
    tick=time.monotonic()
    lineup=torch.tensor(schedule(cfg["seed"])).view(STEPS,BATCH)
    X,S,Q,Y,R,bits=values
    base=signature(cfg)
    def save(n):
        target=p/(version+("%04d.pt"%n))
        state=dict(weights=net.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
                   tag=base,arm=version,step=n,next=n*BATCH)
        if target.exists():
            prev=check_load(target,digest(target),cfg,version,n)
            a,b=start(cfg)
            resume(a,b,prev)
            assert proof(net,opt,(),[lineup[n-1]],[torch.tensor(n)])==proof(a,b,(),[lineup[n-1]],[torch.tensor(n)])
            torch.set_rng_state(state["cpu"])
        else:
            atomic(target,lambda t:torch.save(state,t))
        return digest(target)
    stats=[]
    losses=[]
    decisions=[]
    def update(t,log):
        j=lineup[t-1]
        index=j
        opt.zero_grad(set_to_none=True)
        z=net(X[index],S[index],Q[j])
        loss,parts=practice_loss(net,z,Y[j],R[j])
        address=cell.cost(z.evidence,bits[j])
        loss=loss+address
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if log and (t in (1,2,10,100,110) or not t%64):
            grads={k.replace(".","_"):float(v.grad.norm()) for k,v in net.named_parameters()}
            if t in (1,2):
                assert min(grads.values())>0
            stats.append(dict(step=t,loss=float(loss.detach()),address=float(address.detach()),spelling=float(parts[0]),active=float(parts[1]),
                    release=float(parts[2]),norm=float(g),weights=checksum(net),**grads))
        if 100<t<=110:
            decisions.append(z.evidence.detach().argmax(1))
            losses.append(loss.detach())
    for t in range(1,101):
        update(t,True)
    ck=save(100)
    for t in range(101,111):
        update(t,True)
    expected=proof(net,opt,(),decisions,losses)
    del net,opt
    net,opt=start(cfg)
    resume(net,opt,check_load(p/(version+"0100.pt"),ck,cfg,version,100))
    losses.clear()
    decisions.clear()
    for t in range(101,111):
        update(t,False)
    assert proof(net,opt,(),decisions,losses)==expected
    for t in range(111,STEPS+1):
        update(t,True)
    final=save(STEPS)
    entry=dict(settings=base,arm=version,stats=stats,checkpoint=final,early=ck,proof=expected,
               replay=True,weights=checksum(net),seconds=time.monotonic()-tick)
    store(p/(version+".json"),entry)
    print(cfg["arm"],cfg["seed"],version,round(stats[0]["loss"],5),round(stats[-1]["loss"],5),
          round(entry["seconds"],3),"verified",flush=True)


def completed(p,cfg,ref,blocks,details,get=read):
    assert details["config"]==signature(cfg)
    linked={"reference":digest(ref/"real.json")}
    for mode in t.ARMS[1:]:
        log=get(p/(mode+".json"))
        assert log["settings"]==signature(cfg) and log["arm"]==mode and log["replay"]
        assert log["checkpoint"]==digest(p/(mode+"0768.pt"))
        assert log["early"]==digest(p/(mode+"0100.pt"))
        linked[mode]=digest(p/(mode+".json"))
    summary={s:{} for s in t.STUDY}
    for key,rec in blocks.items():
        mode,suite=key
        assert rec["fit"]==linked[mode] and len(rec["data"])==192
        if suite!="outside" and mode=="reference":
            assert rec["data"]==get(ref/("real_"+suite+".json"))["data"]
        summary[suite][mode]=t.v.diagnostic(rec["data"])
    return dict(fits=linked,panels=summary,grades=t.verdict(summary),settings=signature(cfg),
            scores=signature([blocks[k,u] for k in t.ARMS for u in t.STUDY]),data=signature(details))


def repeat(p,final):
    return dict(source=digest(p/"result.json"),n=1728,cases=final["scores"],
                passed=int(all(row["passed"] for row in final["grades"])))


def run(h,a,i,restart):
    cfg=config(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    ref=former.folder(h,a,i,"open")
    if not restart and not (p/"settings.json").exists():
        store(p/"settings.json",cfg)
    assert read(p/"settings.json")==cfg
    writer,light,tiles=orig.world(h,a,i,"open")
    with torch.no_grad():
        data=prepare_rows(writer.pins,t.practice())
        targets=cell.fields(data[1],data[3],i)
    active,sham=targets
    summary=dict(config=signature(cfg),count=len(active),present=int(active.any(1).sum()),
        true_slots=int(active.sum()),overlap=int((active&sham).sum()),
        labels=signature(active.int().tolist()),rotated=signature(sham.int().tolist()),
        exposure=signature(schedule(i)))
    target=p/"lessons.json"
    if not restart and not target.exists():
        store(target,summary)
    assert read(target)==summary
    if not restart:
        work=list(zip(t.ARMS[1:],targets,strict=True))
        for arm,index in (work if i%2 else work[::-1]):
            if not (p/(arm+".json")).is_file():
                fit(p,cfg,data+(index,),arm)
    suites=t.suites()
    blocks={}
    for mode in t.ARMS:
        src,name=(ref,"real") if mode=="reference" else (p,mode)
        field=restore(src,read(src/"settings.json"),name)
        for suite,records in suites.items():
            out=former.screen(writer,light,tiles,field,records)
            entry=dict(fit=digest(src/(name+".json")),data=out)
            path=p/(mode+"_"+suite+".json")
            if not restart and not path.exists():
                store(path,entry)
            assert read(path)==entry
            blocks[mode,suite]=entry
    record=completed(p,cfg,ref,blocks,summary)
    if not restart and not (p/"result.json").exists():
        store(p/"result.json",record)
    assert read(p/"result.json")==record
    if restart:
        stable=repeat(p,record)
        if not (p/"restart.json").exists():
            store(p/"restart.json",stable)
        assert read(p/"restart.json")==stable
    print(a,i,restart,record["grades"],flush=True)


if __name__=="__main__":
    from bookrack_fit import args as options
    run(**options())
