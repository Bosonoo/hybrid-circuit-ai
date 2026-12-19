"""Do not adjust coefficients. Check both screen contacts and the joint variant against the same parent."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
from join_union import neutral
import release
from clause import ADDED,BASE
from leaf import TESTS,Rollback,Leaf
from folio import Folio,inherited
from trainer import now
from visit_full import fp,write


@torch.no_grad()
def build(o):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(o.checkpoint,"folio.json")
    inherited(prior,parent_check)
    base,state=assembly.load(o.checkpoint,"cpu")
    assert type(base) is Folio
    seed=base.core.seed
    assert prior["seed"]==seed
    folder=ck.private(o.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    meta=dict(parent=o.checkpoint,source=prior["sha256"],seed=seed,usd=0.,device="cpu",os_input=False,
              event=prior["dock_sha"],updates=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src))
    for tag,kind in TESTS.items():
        added=ADDED if kind in (Rollback,Leaf) else 0
        cfg=replace(Config(**state["config"]),stage="rehearse_"+tag)
        info=dict(**meta,stage=cfg.stage,method=tag)
        p=write(folder,tag,dict(state,config=asdict(cfg),stamp=cfg.stamp(),assembly=info,sources=src))
        net,n=assembly.load(p,"cpu")
        assert type(net) is kind and n["assembly"]==info
        assert ck.differences(net.state_dict(),base.state_dict())==0.
        dim=net.dimensions(net.initial(1))
        assert dim["additions"]==prior["dimensions"]["additions"]
        assert sum(dim["state"].values())-sum(prior["dimensions"]["state"].values())==added
        def reduce(u):
            st=u.charges
            assert st.lkey.shape[1]==BASE+added and not st.lkey[:,BASE:].any()
            return u._replace(charges=st._replace(lkey=st.lkey[:,:BASE]))
        assert ck.differences(reduce(net.initial(1)),base.initial(1))==0.
        a,b=net.initial(2),base.initial(2)
        delta=0.
        for _ in range(2):
            obs=neutral(a)
            x,a,aux=net.tick(obs,a)
            y,b,ref=base.tick(obs,b)
            delta=max(delta,ck.differences((x,reduce(a),aux),(y,b,ref)))
        assert delta==0.
        ck.record(folder/(tag+".json"),dict(**info,checkpoint=p,sha256=fp(p),neutral=delta,
                  verified=True,dimensions=dim,live=added))
        rows=ae.fixtures(net,seed,o.checkpoint)
        ck.record(folder/(tag+"_fixture.json"),rows)
        print(seed,tag,delta,sum(v["said"]==v["wanted"] for v in rows),sum(v["loss"] for v in rows),flush=True)
    ck.record(folder/"complete.json",dict(seed=seed,verified=True))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    build(cli.parse_args())
