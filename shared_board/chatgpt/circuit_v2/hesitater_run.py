"""HESITATER. Physical rollouts adapted from hesitate_run on two locked panels."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hesitater_fit import base,actors,prepare,save,digest,read,sig
from hesitater_cases import screen,PANELS,VARIANTS,PIN,SIZE,HOLD,FRESH
from hesitate_run import s,opening,early,intervene,travel

VERSIONS=("prior",*VARIANTS)


def settings(out,reference,panel):
    return dict(parent=digest(out/"settings.json"),trained=digest(out/"result.json"),
       panel=panel,reference=digest(reference/"result.json"),
       code={k:digest(Path(__file__).with_name(k+".py")) for k in
              ("hesitater_run","hesitater_cell","hesitater_cases","hesitater_fit",
               "hesitate_run","hesitate_cell","selfreadr_run","selfread_run",
               "relevance_run","coda_run","notepad_run","notepad_desk")})


def examine(root,policies,bank,items,visits,z,q,panel):
    spec=screen(panel,q)
    path=root/("q%02d.json"%q)
    cfg=sig([spec,z])
    if path.exists():
        assert read(path)["setup"]==cfg
        return digest(path)
    results={}
    selected=None
    for name,actor in policies.items():
        loc=root/name/("q%02d"%q)
        loc.mkdir(exist_ok=True)
        queue=[]
        facts=[]
        signals={}
        for j,(at,doc,proof0,good) in enumerate(visits[name]):
            _,twin,_,_=visits[name][j^1]
            x={}
            if at is not None:
                x,signals[j]=early(actor,bank,spec,(at[0],None),doc,twin,items[j]["origin"])
            else:
                assert not good
            queue.append(s.tally(j,good,x))
            facts.append(x)
        if selected is None:
            assert name=="prior"
            selected=s.pairs(queue)
        branches=[]
        for a,b in selected:
            left=right=-1
            if a in signals and b in signals:
                left=intervene(actor,signals[a],signals[b])[0]
                right=intervene(actor,signals[b],signals[a])[0]
            branches.append(dict(a=a,b=b,swap_a=left,swap_b=right))
        chosen=sorted(set(range(SIZE) if q==PIN else (j for pair in selected for j in pair)))
        motion={str(j):travel(loc,actor,bank,spec,visits[name],j,facts[j],z) for j in chosen}
        results[name]=dict(queue=queue,probes=facts,pairs=branches,motion=motion)
    save(path,dict(setup=cfg,results=results))
    print(q,len(selected),[sum(int(x["probes"][j].get("choice")==1 and x["probes"][k].get("choice")==3)
                for j,k in selected) for x in results.values()],flush=True)
    return digest(path)


@torch.no_grad()
def run(root,arm,i):
    out,actor,active,atlas,_,exams,cfg=prepare(root,arm,i)
    group=actors(out,actor,active,cfg)
    reference=base.folder(root,arm,i)/"test"
    for panel in PANELS:
        home=out/panel
        home.mkdir(exist_ok=True)
        config=settings(out,reference,panel)
        save(home/"settings.json",config)
        opened={}
        proof0={}
        for v,agent in group.items():
            loc=home/v
            loc.mkdir(exist_ok=True)
            details=dict(parent=sig(config),variant=v)
            save(loc/"settings.json",details)
            guarded={}
            opened[v]=opening(loc,agent,atlas,exams[panel],details,guarded)
            proof0[v]=dict(controls=guarded,starts=[u[2] for u in opened[v]])
            print(arm,i,panel,v,sum(a[3] for a in opened[v]),flush=True)
        receipt=sig([config,proof0])
        n=len(HOLD if panel=="earlier" else FRESH)
        queries={str(q):examine(home,group,atlas,exams[panel],opened,receipt,q,panel) for q in range(n)}
        save(home/"result.json",dict(setup=sig(config),openings=proof0,questions=queries))
    save(out/"evaluated.json",{p:digest(out/p/"result.json") for p in PANELS})


if __name__=="__main__":
    base.main(run)
