"""Deterministic CPU preflight on locked parent weights, without fitting."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from longview_audit import checked
from longview_load import origin
from longview_train import (ARMS,VIEWS,setup,sources,checksum,Longview,SEED,parent,count,TICKS,
                            digest,piece,store,signature)


@torch.no_grad()
def trial(root,arm,i,data,meta,secure):
    path,base=origin(root,arm,i)
    setup("cpu",SEED+i)
    base_model=parent(arm[4:],i,path/"parameters.f32",base,arm[:4],False)
    x=torch.from_numpy(data.astype(np.int32))
    full,_=piece(x,1)
    stripped,_=piece(x^0xf000,1)
    assert torch.equal(full,stripped)
    observed=full[6:8,:64]
    expected,prior=base_model(observed)
    outputs=[]
    initial=torch.get_rng_state()
    for mode in VIEWS:
        torch.set_rng_state(initial)
        model=Longview(base_model,mode)
        assert checksum(model.base)==base
        result,end=model(observed)
        assert torch.equal(expected,result)
        for old,new in zip(prior,end[:-1],strict=True):
            assert all(torch.equal(a,b) for a,b in zip(old,new,strict=True))
        altered=observed.clone()
        altered[:,33:]=7
        twin,other=model(altered)
        assert torch.equal(result[:,:33],twin[:,:33])
        probe=checksum(model.goal)
        before,first=model(observed[:,:32])
        after,last=model(observed[:,32:],first)
        torch.testing.assert_close(torch.cat((before,after),1),result,atol=1.e-4,rtol=2.e-5)
        distance=(torch.cat((before,after),1)-result).abs().max().item()
        outputs.append(dict(view=mode,count=count(model),extra=count(model.goal),same=True,labels=True,causal=True,
            state=sum(x.numel() for g in end for x in g)//len(observed),initial=probe,diff=distance,
            initial_actions=signature(expected.argmax(-1).tolist())))
    assert outputs[0]["initial"]==outputs[1]["initial"]
    return dict(arm=arm,seed=i,parent=base,audit=secure,entry=meta["data"],model=sources(),torch=str(torch.__version__),
                fixture=digest(Path(__file__)),checks=outputs)


def run(root,i):
    arr,info,lock=checked(root,i)
    folder=root/("v2longviewcontrol"+str(i))
    folder.mkdir(exist_ok=True)
    for arm in ARMS:
        doc=trial(root,arm,i,arr,info,lock)
        target=folder/(arm+".json")
        if target.exists():
            assert json.loads(target.read_bytes())==doc
        else:
            store(target,doc)
        check=doc["checks"][0]
        print(arm,i,check["count"],check["state"],check["diff"],signature(doc),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("i",type=int,choices=(1,2,3))
    run(**vars(cli.parse_args()))
