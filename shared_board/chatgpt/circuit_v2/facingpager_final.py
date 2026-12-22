"""Use only the original endpoint modes consumed by the paired decision.
Single-threaded, isolated executable. Keep original measurements and settings, including
the first interrupted summary. Neither the decision nor the held outputs are changed.
"""
from contextlib import contextmanager
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingpager_run as source
from facingpager_run import task,digest,read,keep


@contextmanager
def selected():
    # FACINGPAGER names choice diagnostics choose_<rule>. The earlier table
    # also expects unprefixed confidence, random and wording when *displaying*
    # those three old baselines. None of the three is in its decision. Do not
    # manufacture values for missing optional columns or alter the actor.
    o=task.old
    saved=o.ALL
    modes=tuple(z for z in saved if z not in o.GATE[1:])
    assert set(saved)-set(modes)=={"confidence","random","wording"}
    assert set(modes)==set(o.BASIC)|{"choice","redirect","denied"}
    try:
        o.ALL=modes
        yield
    finally:
        o.ALL=saved


def report(path,trials):
    with selected():
        result=source.finish(path,trials)
    return result


def evaluate(h,a,i,again=False):
    # Reproduce source.execute up to the fit and use original responses.
    # Switch report mode only during postprocessing. Retain all scores in
    # their original order for hash verification and public tables.
    import torch
    from shutil import disk_usage
    assert sys.flags.isolated and not sys.flags.optimize
    assert disk_usage(h).free>=15000000000
    source.torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p=source.folder(h,a,i)
    if again:
        assert (p/"result.json").is_file()
    else:
        # Calling fit here is idempotent and verifies every lesson.
        source.execute(h,a,i,"fit")
    cfg=source.config(h,a,i)
    assert read(p/"settings.json")==cfg
    keep(p/"account.json",dict(implementation=digest(Path(__file__)),settings=digest(p/"settings.json")))
    seal=digest(p/"settings.json")
    prior_path=source.run.folder(h,a,i)
    initial,w=source.previous(prior_path,cfg)
    contact=read(prior_path/"contact.json")["fit"]
    parent=source.parent
    active=parent.load(h,a,i,"open",read(parent.folder(h,a,i,"open")/"settings.json"))
    fit=""
    previous=None
    train={}
    evaluated=[]
    for order in source.ORDER:
        panel,d,k=order
        if panel in source.HELD and not fit:
            model=source.fit_gate(initial,w,train,i)
            assert read(p/"fit.json")==dict(setup=seal,fit=model)
            fit=digest(p/"fit.json")
        loc=source.run.destination(p,order)
        if again or not loc.exists():
            if again:
                assert loc.exists()
            if previous!=(panel,d):
                state,books,_=source.prior.roots(h,a,i,"open",panel,d)
                display=source.run.Sweep(active,books)
                base=source.run.records(h,a,i,panel,books)
                menu=task.vary(panel,base)
                previous=panel,d
            start=source.time.monotonic()
            if panel in source.DEV:
                result=source.practice(active,state,panel,d,k,menu[k],base,display,contact)
            else:
                origin=source.old_part(prior_path,cfg,order) if k in task.ASK else None
                result=source.assess(active,state,panel,d,k,menu[k],display,contact,model,origin)
            if again:
                assert result==source.verify(p,order,seal,fit)
            else:
                keep(loc,dict(order=list(order),settings=seal,fit=fit,trial=result,
                    seconds=source.time.monotonic()-start,proof=source.signature(result)))
        out=source.verify(p,order,seal,fit)
        if panel in source.DEV:
            train[order]=out
        else:
            evaluated.extend(out["rows"])
        if k in ("qjob","inverse"):
            print(a,i,panel,d,len(train),len(evaluated),flush=True)
    final=report(p,evaluated)
    keep(p/"result.json",final)
    if again:
        keep(p/"restart.json",source.receipt(p))
    print("FACINGPAGER",a,i,again,final["passed"],final["gain"])


if __name__=="__main__":
    assert len(sys.argv)==5 and sys.argv[4] in ("all","again")
    with source.torch.inference_mode():
        evaluate(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4]=="again")
