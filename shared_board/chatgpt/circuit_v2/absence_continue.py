"""Resume ABSENCE after the frozen parameter count rejected the new flat file.

The original fit, its hashes and first parent observations stay unchanged.
Use this entry point for all three examiner commands.
"""
from pathlib import Path
import argparse
import copy
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from absence_fit import (check as parent,save,read,MODELS,digest,sig,path as location,
                       cases,STYLES,SIZE,SOURCES,raw_weights,identical,receipt,assign)
from absence_run import trial,plan as first_plan
from notepad_run import (verified,segment,episode,files,trace,
                          recovered_files,restore_state,fingerprint)


def check(root,arm,seed,course):
    assert course in SOURCES
    actor,bank,cfg,last=parent(root,arm,seed,"own")
    if course=="own":
        return actor,bank,cfg,last
    folder=location(root,arm,seed)
    result=receipt(folder,cfg,course)
    initial=actor.net.region
    # assign() counts trainable entries. Load into an independent instance
    # with the original parameter registration, freeze it before use and
    # verify the entire tensor digest plus every protected entry.
    updated=copy.deepcopy(initial).requires_grad_(True)
    assign(folder/course/"parameters.f32",updated)
    updated.eval().requires_grad_(False)
    assert raw_weights(updated)==result["parameters"] and raw_weights(initial)==cfg["initial"]
    identical(initial,updated)
    assert not any(x.requires_grad for x in updated.parameters())
    actor.net.region=updated
    return actor,bank,cfg,result


def plan(cfg,course,proof):
    p=first_plan(cfg,course,proof)
    if course!="own":
        p["code"]["absence_continue"]=digest(Path(__file__))
    return p


def settings(root,arm,seed,course):
    actor,bank,cfg,proof=check(root,arm,seed,course)
    where=location(root,arm,seed)/course/"desk"
    where.mkdir(exist_ok=True,parents=True)
    p=plan(cfg,course,proof)
    save(where/"settings.json",p)
    return where,actor,bank,p


def guide(root,arm,seed):
    fresh,_,_=cases()
    tests,_,_=verified()
    for mode in SOURCES:
        where,actor,bank,p=settings(root,arm,seed,mode)
        trial(where,p,actor,bank,"new",fresh)
        for stage in STYLES:
            group=tests[stage]
            trial(where,p,actor,bank,stage,[dict(x,other=group[j^1]["origin"]) for j,x in enumerate(group)])
        del actor,bank


def perform_all(root,arm,seed,course='label'):
    folder,actor,bank,cfg=settings(root,arm,seed,course)
    tests,_,_=verified()
    panels={}
    for stage in STYLES:
        assert read(folder/stage/"assisted.json")["setup"]==sig(cfg)
        for i in range(SIZE//2):
            key=stage+str(i)
            cases=tests[stage][i*2:i*2+2]
            panels[key]=episode(folder/stage,cfg,stage,cases,i,actor,bank)
    save(folder/"result.json",dict(configuration=sig(cfg),panels=panels))


def verify_all(root,arm,seed,course='label'):
    """New process. The continuation receives only numbers, current pixels
    and the simulated document. No saved question or answer is replayed."""
    folder,actor,bank,cfg=settings(root,arm,seed,course)
    tests,_,_=verified()
    report=read(folder/"result.json")
    assert report["configuration"]==sig(cfg) and len(report["panels"])==SIZE
    receipt={}
    for stage in STYLES:
        for i in range(SIZE//2):
            path,papers,_=files(folder/stage,i)
            assert digest(path)==report["panels"][stage+str(i)]
            stored=read(path)
            assert stored["text"]==digest(papers)
            text=read(papers)
            for side,row in enumerate(stored["steps"]):
                if not stored["states"][side]:
                    continue
                j=2*i+side
                # Regenerate the entire direct Chat branch. There is no way
                # for the actor to consume the examiner's earlier reply.
                q=folder/stage/("state%02d.pt"%j)
                assert digest(q)==stored["states"][side]
                prior=restore_state(q)
                assert fingerprint(prior[0])==row["edit"]["review"]
                document=recovered_files(row,side,text)
                new={}
                segment(new,actor,bank,tests[stage][j],"check","check",prior,document)
                result,wave,reply=new["check"]
                assert result==row["check"] and reply==text[str(side)+"check"]
                receipt[stage+str(j)]=dict(restored=digest(q),ticks=len(wave),score=sig(result),
                       trace=trace(wave),start=result["before"],end=result["review"])
        print(arm,seed,course,stage,"replayed",len(receipt),flush=True)
    save(folder/"restart.json",dict(exam=digest(folder/"result.json"),verified=receipt))


MODES=dict(assist=guide,live=perform_all,verify=verify_all)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("arm",choices=MODELS)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("mode",choices=MODES)
    v=cli.parse_args()
    with torch.inference_mode():
        MODES[v.mode](v.root,v.arm,v.seed)
